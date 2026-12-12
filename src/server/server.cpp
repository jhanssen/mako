#include "server/server.hpp"

#include "server/anthropic.hpp"
#include "server/json.hpp"
#include "server/openai.hpp"
#include "server/protocol.hpp"
#include "server/status.hpp"
#include "server/status_page.hpp"
#include "http/access.hpp"
#include "log/log.hpp"
#include "gen/loop_guard.hpp"
#include "gen/pool.hpp"
#include "vision/image.hpp"
#include "vision/prompt.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <glaze/glaze.hpp>
#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <memory>
#include <format>
#include <mutex>
#include <print>
#include <random>
#include <span>

namespace mako::server {

namespace {

const char* end_name(End e)
{
    switch (e) {
    case End::stop: return "stop";
    case End::tool_calls: return "tool calls";
    case End::length: return "length";
    case End::stop_sequence: return "stop sequence";
    case End::cancelled: return "cancelled";
    }
    return "?";
}

void log_result(const std::string& id, const gen::GenerateResult& r, const char* finish, const std::string& conv)
{
    const auto rate = [](size_t n, double ms) { return ms > 0 ? n / ms * 1e3 : 0.0; };
    const size_t read = r.prompt_tokens - r.reused_tokens, n = r.tokens.size();
    log::info("{}: prompt {} tokens ({} reused), prefill {} in {:.0f} ms ({:.0f} tok/s), generated {} in {:.0f} ms "
              "({:.1f} tok/s, {:.1f} ms/token){}, {}; {}",
                 id, r.prompt_tokens, r.reused_tokens, read, r.prefill_ms, rate(read, r.prefill_ms), n, r.decode_ms,
                 rate(n, r.decode_ms), r.decode_ms / double(std::max<size_t>(n, 1)),
                 r.drafts ? std::format(", {:.0f}% of drafts kept{}", 100.0 * r.accepted / r.drafts,
                                        r.lookup_drafts ? std::format(" ({} of {} from the context)", r.lookup_accepted,
                                                                      r.lookup_drafts)
                                                        : "")
                          : "",
                 finish, conv);
}

// Where a prompt left the context the conversation held (an edited message, or a history rendered otherwise than
// the model wrote it), with the tokens around it, each shown as its own piece.
void log_divergence(const std::string& id, const gen::GenerateResult& r, const text::Tokenizer& tok)
{
    if (r.respelled)
        log::info("{}: the prompt spells the context's {} tokens from token {} on with other tokens; kept the context's",
                  id, r.respelled, r.respelled_at);
    if (!r.diverged)
        return;
    const auto& d = *r.diverged;
    const auto show = [&](const std::vector<int32_t>& ids, size_t from, size_t at) {
        std::string s;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (from + i == at)
                s += " >>";
            s += " ";
            for (char c : tok.decode(std::span(&ids[i], 1))) {
                if (c == '\n')
                    s += "\\n";
                else if (c == '\t')
                    s += "\\t";
                else
                    s += c;
            }
            s += std::format("[{}]", ids[i]);
        }
        return s;
    };
    log::info("{}: the prompt differs from {} ({} tokens) at token {}{}; context:{}; prompt:{}", id,
              d.conversation ? std::format("conversation {}'s context", *d.conversation) : "the context", d.held, d.at,
              d.prompt_at != d.at ? std::format(" (the prompt's token {})", d.prompt_at) : "",
              show(d.context, d.from, d.at), show(d.prompt, d.prompt_from, d.prompt_at));
}

} // namespace

constexpr auto kKeepalive = std::chrono::seconds(5);
constexpr auto kProgressEvery = std::chrono::seconds(5);

struct Server::Impl {
    Models& models;
    uint32_t max_context = 0, n_vocab = 0; // the LLM's (the same after a reload)
    const text::Tokenizer& tok;
    const chat::Template& tmpl;
    ServerOptions opts;
    ThinkingOptions thinking;
    gen::SessionPool pool;
    std::vector<int32_t> user_turn; // the tokens opening a user turn: the system prompt and tools come before the first
    std::atomic<uint32_t> in_flight = 0; // accepted chat requests, generating or waiting
    httplib::Server http;
    std::atomic<uint64_t> next_id = 0; // handlers run on several threads
    StatusBoard board;

    Impl(Models& m, const text::Tokenizer& t, const chat::Template& tm, ServerOptions o)
        : models(m), max_context(m.first_llm().max_context()), n_vocab(m.first_llm().n_vocab()), tok(t), tmpl(tm),
          opts(std::move(o)), thinking(thinking_support(tm)),
          pool(m.first_llm(), opts.park_bytes, opts.max_conversations, std::chrono::milliseconds(opts.slice_ms),
               opts.model_id)
    {
        models.attach(pool, opts.model_id);
        thinking.default_effort = opts.reasoning_effort;
        for (const char* t : {"<|user|>", "<｜User｜>"})
            if (const int32_t id = tok.find(t); id >= 0 && user_turn.empty())
                user_turn = {id};
        // Hy4: the role's name between two control tokens.
        if (const int32_t start = tok.find("<｜hy_start:opensource｜>"), middle = tok.find("<｜hy_middle:opensource｜>");
            user_turn.empty() && start >= 0 && middle >= 0) {
            user_turn = {start};
            std::ranges::copy(tok.encode("user", false), std::back_inserter(user_turn));
            user_turn.push_back(middle);
        }
    }

    using ErrorBody = std::function<std::string(const std::string&, const char*)>;
    using MakeProtocol = std::function<std::unique_ptr<Protocol>(const ChatRequest&, const std::string& id)>;
    // A generation request in any protocol: parse makes the request, make its response encoder.
    void serve(const httplib::Request& req, httplib::Response& res, const std::function<ChatRequest()>& parse,
               const ErrorBody& error, const char* id_prefix, const MakeProtocol& make);
    void count_tokens(const httplib::Request& req, httplib::Response& res);
    // A request's images, sized when it is parsed and encoded when it runs.
    struct Images {
        std::vector<vision::Prepared> prepared;
        std::vector<uint64_t> keys;
        std::vector<gen::GenerateParams::PromptRows> rows;
    };
    // The rendered prompt with each image placeholder expanded to its image's rows (the images decoded and sized,
    // not yet encoded). Throws BadRequest without a projector.
    std::vector<int32_t> expand(ChatRequest& cr, std::vector<int32_t> prompt, Images& images) const;
    // Encodes the images that end past the first `reused` prompt tokens (or takes them from the cache) and points
    // their rows at them; the outputs are kept alive in `held`. In the request's turn.
    void encode_images(const Images& images, size_t reused, std::span<gen::GenerateParams::PromptRows> rows,
                       std::vector<std::shared_ptr<const vision::Encoder::Output>>& held);
    std::list<std::pair<uint64_t, std::shared_ptr<const vision::Encoder::Output>>> image_cache; // recent first
    struct Outcome {
        std::string conv;     // its conversation, for the log
        size_t conversation = 0;
        size_t loop_keep = 0; // a loop ended the answer: the generated tokens up to its first time through
    };
    // Runs request `id` in its turns, on its conversation; on_delta gets each increment and `idle` each token that
    // adds none (false from either: the client went away), `begin` runs when its first turn comes (false: give up).
    // False when it gave up before generating.
    bool generate(const std::string& id, const std::vector<int32_t>& prompt, ChatRequest& cr, OutputParser& parser,
                  const std::function<bool(const Delta&)>& on_delta, bool& stopped, Images* images,
                  const std::function<bool()>& begin, gen::GenerateResult& r, Outcome& out,
                  const std::function<bool()>& idle = {});
    CacheCounters cache() const { return opts.cache_counters ? opts.cache_counters() : CacheCounters{}; }
    // Takes request `id` off the status board when it ends (with its result once finished() is called).
    struct OnBoard {
        StatusBoard& board;
        std::string id;
        ~OnBoard() { board.finished(id, {}, nullptr, 0, {}); }
    };
};

std::vector<int32_t> Server::Impl::expand(ChatRequest& cr, std::vector<int32_t> prompt, Images& images) const
{
    if (cr.images.empty())
        return prompt;
    if (!opts.vision || !opts.mmproj)
        throw BadRequest("this server takes no images (start it with --mmproj)");
    std::vector<uint32_t> counts, cols;
    for (const std::string& bytes : cr.images) {
        vision::Prepared p;
        try {
            p = vision::prepare(opts.mmproj->prep, vision::decode_image(std::as_bytes(std::span(bytes))));
        } catch (const std::exception& e) {
            throw BadRequest(std::format("image: {}", e.what()));
        }
        unsigned char d[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(bytes.data(), CC_LONG(bytes.size()), d);
        uint64_t key = 0;
        std::memcpy(&key, d, sizeof(key));
        counts.push_back(vision::Encoder::rows_for(*opts.mmproj, p));
        cols.push_back(vision::Encoder::cols_for(*opts.mmproj, p));
        images.keys.push_back(key);
        images.prepared.push_back(std::move(p));
    }
    cr.images.clear();
    const int32_t ph = tok.find(vision::placeholder(opts.mmproj->prep.kind));
    if (ph < 0)
        throw BadRequest("the model's vocabulary has no image placeholder");
    auto out = vision::expand_images(prompt, ph, counts, images.keys, cols);
    images.rows = std::move(out.rows);
    return std::move(out.tokens);
}

void Server::Impl::encode_images(const Images& images, size_t reused,
                                 std::span<gen::GenerateParams::PromptRows> rows,
                                 std::vector<std::shared_ptr<const vision::Encoder::Output>>& held)
{
    constexpr size_t kCached = 8;
    for (size_t i = 0; i < images.prepared.size(); ++i) {
        if (rows[i].rows.pos + rows[i].rows.count <= reused)
            continue;
        const uint64_t key = images.keys[i];
        auto it = std::ranges::find(image_cache, key, &decltype(image_cache)::value_type::first);
        std::shared_ptr<const vision::Encoder::Output> out;
        if (it != image_cache.end()) {
            out = it->second;
            image_cache.erase(it);
        } else {
            const auto t0 = std::chrono::steady_clock::now();
            out = std::make_shared<const vision::Encoder::Output>(opts.vision->encode(images.prepared[i]));
            log::info("image {}x{}: {} rows in {:.0f} ms", images.prepared[i].width, images.prepared[i].height,
                      out->rows, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        image_cache.emplace_front(key, out);
        if (image_cache.size() > kCached)
            image_cache.pop_back();
        if (out->rows != rows[i].rows.count)
            throw std::runtime_error("image rows differ from their placeholders");
        rows[i].rows.rows = out->embd.data();
        held.push_back(std::move(out));
    }
}

bool Server::Impl::generate(const std::string& id, const std::vector<int32_t>& prompt, ChatRequest& cr,
                            OutputParser& parser, const std::function<bool(const Delta&)>& on_delta, bool& stopped,
                            Images* images, const std::function<bool()>& begin, gen::GenerateResult& r, Outcome& out,
                            const std::function<bool()>& idle)
{
    std::vector<std::shared_ptr<const vision::Encoder::Output>> held;
    cr.gen.prefill_piece = opts.prefill_piece;
    // Conversations with the same system prompt and tools share everything before the first user turn.
    if (const auto it = std::ranges::search(prompt, user_turn).begin(); !user_turn.empty() && it != prompt.end())
        cr.gen.fork_point = size_t(it - prompt.begin());
    cr.gen.stop_tokens = {tok.eos(), tok.eot(), tok.find("<|observation|>")};
    cr.gen.text = gen::GenerateParams::Text{
        .piece = [this](int32_t id) { return tok.decode(std::span(&id, 1)); },
        .control = [this](int32_t id) { return tok.decode(std::span(&id, 1), false).empty(); },
        .encode = [this](std::string_view s) { return tok.encode(s, false); },
    };
    const uint32_t room = max_context - uint32_t(prompt.size());
    cr.gen.max_tokens = cr.gen.max_tokens ? std::min(cr.gen.max_tokens, room) : room;
    cr.gen.speculative = opts.speculative;
    cr.gen.lookup_match = opts.lookup_match;
    // The reasoning budget, cut to leave a capped reply room to answer.
    uint32_t budget = cr.reasoning_budget.value_or(opts.reasoning_budget);
    if (cr.max_tokens_given && cr.gen.max_tokens >= 1024) {
        const uint32_t m = cr.gen.max_tokens, cap = m / 2;
        budget = budget ? std::min(budget, cap) : cap;
    }
    std::optional<ReasoningBudget> rb;
    if (budget && cr.reasoning_first)
        rb.emplace(tok, budget);
    if (cr.tool_required)
        parser.require_call(cr.tool_name);
    // The loop guard sees the reasoning and the answer's text outside code blocks; `base` is the generated tokens
    // before what it holds.
    std::optional<gen::LoopGuard> guard;
    if (opts.loop_guard)
        guard.emplace(opts.loop_guard);
    const int32_t think_end = control_token(tok, "</think>");
    size_t generated = 0, base = 0;
    bool close_reasoning = false, in_code = false;
    std::string fence_tail; // the answer's last two characters, for a ``` split across deltas
    size_t& loop_keep = out.loop_keep;
    loop_keep = 0;
    if (rb || cr.tool_required || guard)
        cr.gen.forced = [&, nv = n_vocab](const float* logits) {
            if (close_reasoning && parser.in_reasoning())
                return think_end;
            if (rb && parser.in_reasoning())
                return rb->forced(logits, nv);
            return parser.forced();
        };
    // A line every kProgressEvery or more while a long prompt is read, and one when it is done if any was logged.
    struct Reading {
        std::chrono::steady_clock::time_point start, last, seen;
        size_t from = 0, total = 0, logged = 0;
        bool started = false;
    } reading;
    cr.gen.progress = [&](size_t read, size_t total) {
        const auto now = std::chrono::steady_clock::now();
        if (!reading.started) {
            reading = {now, now, now, read, total, 0, true};
            return;
        }
        reading.seen = now;
        if (now - reading.last < kProgressEvery || read <= reading.from)
            return;
        reading.last = now;
        reading.logged = read;
        const double s = std::chrono::duration<double>(now - reading.start).count();
        const double rate = double(read - reading.from) / s;
        log::info("{}: prompt read {} of {} tokens ({:.0f}%), {:.0f} tok/s, ~{:.0f} s left", id, read, total,
                  100.0 * read / total, rate, double(total - read) / rate);
    };
    const auto read_done = [&] {
        if (!reading.logged || reading.logged >= reading.total)
            return;
        const double s = std::chrono::duration<double>(reading.seen - reading.start).count();
        log::info("{}: prompt read {} of {} tokens (100%), {:.0f} tok/s", id, reading.total, reading.total,
                  double(reading.total - reading.from) / s);
        reading.logged = reading.total;
    };
    bool client_gone = false;
    gen::SessionPool::Pick pick;
    const auto start = [&](gen::GenerateParams& p) {
        if (begin && !begin())
            return false;
        board.started(id);
        if (images && !images->prepared.empty()) {
            p.input_rows = images->rows;
            p.fill_rows = [&](size_t reused, std::span<gen::GenerateParams::PromptRows> rows) {
                encode_images(*images, reused, rows, held);
            };
        }
        return true;
    };
    // The LLM in memory for the whole request (an image request waits for it to end, then swaps).
    const auto lease = models.llm();
    const bool ran = pool.generate(prompt, cr.gen, [&](int32_t token) {
        Delta d;
        if (rb)
            rb->push(token, parser.in_reasoning());
        const bool reasoning = parser.in_reasoning();
        const bool more = parser.push(token, d);
        if (!d.empty() && !on_delta(d)) {
            client_gone = true;
            return false;
        }
        if (d.empty() && idle && !idle()) {
            client_gone = true;
            return false;
        }
        stopped = !more;
        ++generated;
        if (generated == 1 || generated % 64 == 0) {
            pool.snapshot();
            if (generated == 1) {
                read_done();
                board.decoding(id, cache());
            }
            else
                board.cache(cache());
        }
        board.generated(id, generated);
        if (!guard || !more)
            return more;
        const std::string seen = fence_tail + d.content;
        for (size_t at = 0; (at = seen.find("```", at)) != std::string::npos; at += 3)
            in_code = !in_code;
        fence_tail = seen.substr(seen.size() - std::min<size_t>(seen.size(), 2));
        if (!parser.in_text() || in_code || token == think_end) {
            guard->reset();
            base = generated;
            if (token == think_end)
                close_reasoning = false;
            return true;
        }
        if (!guard->push(token))
            return true;
        log::info("repetition loop in the {} ({} tokens a time through, from generated token {})",
                  reasoning ? "reasoning" : "answer", guard->period(), base + guard->start());
        if (reasoning && think_end >= 0) {
            close_reasoning = true;
            guard->reset();
            base = generated;
            return true;
        }
        loop_keep = base + guard->start() + guard->period();
        return false;
    }, r, pick, start);
    if (!ran)
        return false;
    out.conversation = pick.index;
    out.conv = std::format("conversation {}{}{}, {} kept ({:.2f} of {:.1f} GB parked){}", pick.index,
                       pick.fresh     ? " (new)"
                       : pick.forked ? std::format(" (new, from {}'s first {} tokens)", pick.forked_from, pick.usable)
                                     : "", pick.switches ? std::format(", {} turns ({:.0f} ms switching)", pick.switches + 1, pick.switch_ms) : "",
                       pick.conversations, pick.parked / 1e9, pool.budget() / 1e9,
                       pick.evicted ? std::format(", {} given up", pick.evicted) : "");
    Delta d;
    parser.finish(d);
    if (!d.empty() && !client_gone)
        on_delta(d);
    if (rb && rb->how())
        log::info("reasoning {} after {} tokens (budget {})", rb->how() == 1 ? "closed early" : "cut", rb->thought(),
                  budget);
    return true;
}

void Server::Impl::serve(const httplib::Request& req, httplib::Response& res, const std::function<ChatRequest()>& parse,
                         const ErrorBody& error, const char* id_prefix, const MakeProtocol& make)
{
    const auto fail = [&](int status, const std::string& msg, const char* type = "invalid_request_error") {
        res.status = status;
        res.set_content(error(msg, type), "application/json");
    };
    ChatRequest cr;
    std::vector<int32_t> prompt;
    auto images = std::make_shared<Images>();
    if (!opts.dump_dir.empty()) {
        static std::atomic<uint64_t> dumped = 0;
        if (std::FILE* f = std::fopen(std::format("{}/request-{}.json", opts.dump_dir, ++dumped).c_str(), "w")) {
            std::fwrite(req.body.data(), 1, req.body.size(), f);
            std::fclose(f);
        }
    }
    try {
        cr = parse();
        const auto rendered = tmpl.render(cr.context);
        prompt = expand(cr, tok.encode(rendered.text, rendered.input), *images);
        cr.reasoning_first = !prompt.empty() && prompt.back() == control_token(tok, "<think>");
    } catch (const std::exception& e) {
        return fail(400, e.what());
    }
    if (prompt.size() >= max_context)
        return fail(400, std::format("the prompt is {} tokens; the context holds {}", prompt.size(),
                                     max_context));
    if (in_flight.fetch_add(1) > opts.max_waiting) {
        --in_flight;
        res.set_header("Retry-After", "2");
        return fail(503, std::format("{} requests are already waiting", opts.max_waiting), "server_busy");
    }
    // Held until the response is done (the streaming provider keeps a copy).
    const auto slot = std::shared_ptr<void>(nullptr, [this](void*) { --in_flight; });
    const std::string id = std::format("{}{}", id_prefix, ++next_id);
    std::shared_ptr<Protocol> proto = make(cr, id);
    if (!cr.stream) {
        const auto closed = req.is_connection_closed;
        try {
            OutputParser parser(tok, cr.tools, cr.stop, cr.reasoning_first);
            bool stopped = false;
            cr.gen.cancelled = closed;
            gen::GenerateResult r;
            Outcome out;
            board.arrived(id, prompt.size());
            const OnBoard on_board{board, id};
            if (!generate(id, prompt, cr, parser, [&](const Delta&) { return !closed(); }, stopped, images.get(),
                          [&] { return !closed(); }, r, out))
                return; // gave up while waiting
            const size_t loop_keep = out.loop_keep;
            const End e = loop_keep ? End::stop : end_of(r, parser, stopped);
            log_divergence(id, r, tok);
            log_result(id, r, end_name(e), out.conv);
            board.finished(id, r, end_name(e), out.conversation, cache());
            if (loop_keep) { // the reply up to the loop's first time through
                OutputParser kept(tok, cr.tools, cr.stop, cr.reasoning_first);
                Delta d;
                for (size_t i = 0; i < loop_keep; ++i)
                    kept.push(r.tokens[i], d);
                kept.finish(d);
                res.set_content(proto->whole(e, kept, r), "application/json");
                return;
            }
            res.set_content(proto->whole(e, parser, r), "application/json");
        } catch (const std::exception& e) {
            fail(500, e.what(), "server_error");
        }
        return;
    }

    // The provider runs after this handler returns; the check only holds the socket.
    cr.gen.cancelled = req.is_connection_closed;
    auto shared = std::make_shared<ChatRequest>(std::move(cr));
    res.set_chunked_content_provider("text/event-stream", [this, shared, proto, prompt = std::move(prompt), id, slot,
                                                           images](size_t, httplib::DataSink& sink) {
        auto last = std::chrono::steady_clock::now();
        const auto write = [&](const std::string& s) {
            if (s.empty())
                return true;
            last = std::chrono::steady_clock::now();
            return sink.write(s.data(), s.size());
        };
        // An SSE comment after a few seconds without output (waiting for a turn, a long prefill, hidden reasoning):
        // clients drop streams idle for their body timeout. Polled on this thread.
        const auto keepalive = [&] {
            return std::chrono::steady_clock::now() - last < kKeepalive || write(": keepalive\n\n");
        };
        struct Restore {
            std::function<bool()>& f;
            std::function<bool()> saved;
            ~Restore() { f = std::move(saved); }
        } restore{shared->gen.cancelled, shared->gen.cancelled};
        shared->gen.cancelled = [&] { return !keepalive() || restore.saved(); };
        try {
            OutputParser parser(tok, shared->tools, shared->stop, shared->reasoning_first);
            bool stopped = false;
            gen::GenerateResult r;
            Outcome out; // a loop ends a stream where it was found: what it sent cannot be taken back
            board.arrived(id, prompt.size());
            const OnBoard on_board{board, id};
            const auto begin = [&] { return !shared->gen.cancelled() && write(proto->begin(uint32_t(prompt.size()))); };
            // A delta the protocol does not send (hidden reasoning) still keeps the stream alive and notices a close.
            const auto on_delta = [&](const Delta& d) {
                const std::string s = proto->delta(d);
                return s.empty() ? !shared->gen.cancelled() : write(s);
            };
            if (!generate(id, prompt, *shared, parser, on_delta, stopped, images.get(), begin, r, out,
                          [&] { return !shared->gen.cancelled(); }))
                return false; // gave up while waiting
            const End e = out.loop_keep ? End::stop : end_of(r, parser, stopped);
            log_divergence(id, r, tok);
            log_result(id, r, end_name(e), out.conv);
            board.finished(id, r, end_name(e), out.conversation, cache());
            if (e == End::cancelled)
                return false;
            write(proto->end(e, parser, r));
        } catch (const std::exception& e) {
            log::error("{}: {}", id, e.what());
            write(proto->stream_error(e.what()));
        }
        sink.done();
        return true;
    });
}

void Server::Impl::count_tokens(const httplib::Request& req, httplib::Response& res)
{
    try {
        auto cr = parse_messages_request(req.body, opts.sampling, true, thinking);
        const auto rendered = tmpl.render(cr.context);
        Images images;
        res.set_content(count_tokens_body(uint32_t(expand(cr, tok.encode(rendered.text, rendered.input), images).size())),
                        "application/json");
    } catch (const std::exception& e) {
        res.status = 400;
        res.set_content(anthropic_error(e.what(), "invalid_request_error"), "application/json");
    }
}

Server::Server(Models& models, const text::Tokenizer& tok, const chat::Template& tmpl, ServerOptions opts)
    : impl_(std::make_unique<Impl>(models, tok, tmpl, std::move(opts)))
{
    auto& h = impl_->http;
    h.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        const auto& keys = impl_->opts.api_keys;
        const bool ok = req.path == "/health" || req.path == "/status" || // the page holds no data
                        http::allowed(req.get_header_value("Authorization"), req.get_header_value("x-api-key"),
                                      req.get_header_value("Host"), req.get_header_value("Origin"), keys);
        if (ok)
            return httplib::Server::HandlerResponse::Unhandled;
        const char* message = keys.empty() ? "without an API key, requests from web pages or other hosts are refused"
                                           : "invalid API key";
        res.status = keys.empty() ? 403 : 401;
        res.set_content(req.path.starts_with("/v1/messages")
                            ? anthropic_error(message, keys.empty() ? "permission_error" : "authentication_error")
                            : error_body(message, keys.empty() ? "permission_denied" : "invalid_api_key"),
                        "application/json");
        return httplib::Server::HandlerResponse::Handled;
    });
    const auto chat = [this](const httplib::Request& req, httplib::Response& res) {
        auto& im = *impl_;
        const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                                    std::chrono::system_clock::now().time_since_epoch())
                                    .count();
        im.serve(
            req, res, [&] { return parse_chat_request(req.body, im.opts.sampling, im.thinking); },
            [](const std::string& m, const char* t) { return error_body(m, t); }, "chatcmpl-",
            [&](const ChatRequest& cr, const std::string& id) {
                return openai_protocol(id, created, im.opts.model_id, cr.include_usage);
            });
    };
    h.Post("/v1/chat/completions", chat);
    h.Post("/chat/completions", chat);
    const auto messages = [this](const httplib::Request& req, httplib::Response& res) {
        auto& im = *impl_;
        im.serve(
            req, res, [&] { return parse_messages_request(req.body, im.opts.sampling, false, im.thinking); },
            [](const std::string& m, const char* t) {
                const std::string_view type(t);
                return anthropic_error(m, type == "server_busy" ? "overloaded_error"
                                          : type == "server_error" ? "api_error"
                                                                   : t);
            },
            "msg_", [&](const ChatRequest& cr, const std::string& id) {
                return anthropic_protocol(id, im.opts.model_id, cr.show_reasoning);
            });
    };
    h.Post("/v1/messages", messages);
    h.Post("/v1/messages/count_tokens",
           [this](const httplib::Request& req, httplib::Response& res) { impl_->count_tokens(req, res); });
    const auto list_models = [this](const httplib::Request&, httplib::Response& res) {
        const auto& im = *impl_;
        res.set_content(models_body(im.opts.model_id, im.max_context, im.opts.mmproj && im.opts.vision),
                        "application/json");
    };
    // Lending the LLM's memory to another process on this machine (an image server): see Models.
    impl_->models.lender().install(h);
    h.Get("/v1/models", list_models);
    h.Get("/models", list_models);
    h.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"status":"ok"})", "application/json");
    });
    h.Get("/v1/status", [this](const httplib::Request&, httplib::Response& res) {
        auto& im = *impl_;
        const StatusHeader head{im.opts.model_id, im.max_context,      im.opts.cache_gb,       im.opts.resident,
                                im.pool.budget(),  im.in_flight.load(), im.models.resident()};
        res.set_content(im.board.json(head, im.pool.info()), "application/json");
    });
    h.Get("/status", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(status_page, "text/html; charset=utf-8");
    });
}

Server::~Server() = default;

bool Server::run()
{
    return impl_->http.listen(impl_->opts.host, impl_->opts.port);
}

void Server::stop()
{
    impl_->models.lender().stop(); // a loan holds a connection the server waits for
    impl_->http.stop();
}

} // namespace mako::server
