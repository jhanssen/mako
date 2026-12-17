// DeepSeek-V4.1 against the reference engine's logits (top 64 per position, tests/data/ds41_*_ref.bin), one mode per
// ctest entry:
//   prefill  1300 positions of prose through prefill (the quick check)
//   short    the same, and step by step
//   long     the last 1024 of 24576 positions (the candidate stage active), through prefill (early rows skipping
//            layers) and as decode steps
//   long_noskip  the same prefill with every row through every layer
//   penalty  the miss penalty at 0.1: KL bounded and fewer misses than without (over the first 300 steps)
//   q6k      dense weights re-quantized to Q6_K: KL bounded, through prefill and the first 300 steps
//   dspark   with the drafter (a directory or GGUF; skipped without one): greedy output with drafts equals it without
//   lookup   drafts from repeats of the context (a prompt that repeats its start, so the model goes on repeating):
//            greedy output equals it without, most drafts come from the context and are kept
//   pool     two conversations on two threads taking turns on one engine at every step (with the drafter when
//            given): each request's tokens and logits as with its conversation alone, bit for bit
// and `import <logits.f32> <out.bin> [positions]` (rows of n_vocab floats, the last `positions` of them) to write the
// data from a full reference dump.
//   ds41_ref_test <model-00001.gguf> <engram.gguf> <mode> [dspark dir or gguf]
#include "dsv41/config.hpp"
#include "dsv41/engram.hpp"
#include "dsv41/engine.hpp"
#include "gen/pool.hpp"
#include "gen/session.hpp"

#include <algorithm>
#include <tuple>
#include <thread>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <numeric>
#include <print>
#include <string>
#include <vector>

#ifndef MAKO_TEST_DATA
#define MAKO_TEST_DATA "tests/data"
#endif

namespace {

namespace fs = std::filesystem;
const fs::path kData = MAKO_TEST_DATA;
constexpr uint32_t kTopK = 64;
int failures = 0;

void check(bool ok, const std::string& what)
{
    std::println("  {}  {}", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

std::vector<double> log_softmax(const float* x, size_t n)
{
    double m = x[0];
    for (size_t i = 1; i < n; ++i)
        m = std::max(m, double(x[i]));
    double s = 0;
    for (size_t i = 0; i < n; ++i)
        s += std::exp(double(x[i]) - m);
    const double lse = m + std::log(s);
    std::vector<double> out(n);
    for (size_t i = 0; i < n; ++i)
        out[i] = double(x[i]) - lse;
    return out;
}

std::vector<int32_t> read_ids(const fs::path& p)
{
    std::ifstream in(p);
    std::vector<int32_t> ids;
    for (std::string tok; std::getline(in, tok, ',');)
        if (!tok.empty())
            ids.push_back(std::stoi(tok));
    return ids;
}

struct RefTopK {
    uint32_t positions = 0, k = 0;
    std::vector<float> lse;
    std::vector<std::vector<std::pair<int32_t, float>>> top;
};

bool load_ref(const fs::path& p, RefTopK& r)
{
    std::ifstream in(p, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(&r.positions), 4) || !in.read(reinterpret_cast<char*>(&r.k), 4))
        return false;
    r.lse.resize(r.positions);
    r.top.assign(r.positions, std::vector<std::pair<int32_t, float>>(r.k));
    for (uint32_t i = 0; i < r.positions; ++i) {
        in.read(reinterpret_cast<char*>(&r.lse[i]), 4);
        for (auto& [id, v] : r.top[i]) {
            in.read(reinterpret_cast<char*>(&id), 4);
            in.read(reinterpret_cast<char*>(&v), 4);
        }
    }
    return bool(in);
}

int import_ref(const std::string& src, const std::string& dst, uint32_t n_vocab, uint32_t last)
{
    std::ifstream in(src, std::ios::binary | std::ios::ate);
    if (!in)
        return std::println(stderr, "cannot open {}", src), 1;
    const uint64_t rows = uint64_t(in.tellg()) / 4 / n_vocab, n = last && last < rows ? last : rows;
    in.seekg(int64_t((rows - n) * n_vocab * 4));
    std::ofstream out(dst, std::ios::binary);
    const uint32_t n32 = uint32_t(n), k = kTopK;
    out.write(reinterpret_cast<const char*>(&n32), 4);
    out.write(reinterpret_cast<const char*>(&k), 4);
    std::vector<float> x(n_vocab);
    std::vector<int32_t> order(n_vocab);
    for (uint64_t pos = 0; pos < n; ++pos) {
        in.read(reinterpret_cast<char*>(x.data()), int64_t(n_vocab) * 4);
        const auto ls = log_softmax(x.data(), n_vocab);
        const float lse = float(x[0] - ls[0]);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) { return x[a] > x[b]; });
        out.write(reinterpret_cast<const char*>(&lse), 4);
        for (uint32_t i = 0; i < k; ++i) {
            out.write(reinterpret_cast<const char*>(&order[i]), 4);
            out.write(reinterpret_cast<const char*>(&x[order[i]]), 4);
        }
    }
    std::println("wrote {} positions of top-{} reference logits to {}", n, k, dst);
    return 0;
}

// KL(ref || ours) over the reference's top-k and top-1 agreement; reference row i is position from + i.
struct Parity {
    const RefTopK& ref;
    uint32_t from = 0;
    double kl_sum = 0, agree = 0, mass = 0;
    uint32_t n = 0;

    void add(uint32_t pos, const float* logits, size_t n_vocab)
    {
        if (pos < from || pos - from >= ref.positions)
            return;
        const uint32_t r = pos - from;
        const auto ours = log_softmax(logits, n_vocab);
        double kl = 0, m = 0;
        for (const auto& [id, v] : ref.top[r]) {
            const double lp = v - ref.lse[r];
            kl += std::exp(lp) * (lp - ours[id]);
            m += std::exp(lp);
        }
        kl_sum += kl;
        mass += m;
        agree += int(std::max_element(logits, logits + n_vocab) - logits) == ref.top[r][0].first;
        ++n;
    }
    double kl() const { return n ? kl_sum / n : 0; }
    double top1() const { return n ? agree / n : 0; }
    // `expected`: the positions added (0: all of the reference's).
    void check_limits(const std::string& what, double kl_limit, double top1_limit, uint32_t expected = 0) const
    {
        check(n == (expected ? expected : ref.positions) && kl() < kl_limit && top1() > top1_limit,
              std::format("{} ({} positions): KL mean {:.5f} (limit {}), top-1 {:.2f}% (limit {}%), top-{} mass {:.3f}",
                          what, n, kl(), kl_limit, 100 * top1(), 100 * top1_limit, ref.k, n ? mass / n : 0));
    }
};

} // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc >= 4 && std::string_view(argv[1]) == "import")
        return import_ref(argv[2], argv[3], 129280, argc > 4 ? uint32_t(std::stoul(argv[4])) : 0);
    if (argc < 4) {
        std::println(stderr,
                     "usage: ds41_ref_test <model-00001.gguf> <engram.gguf> short|long|penalty|q6k|dspark|lookup|pool [dspark dir or gguf]");
        return 2;
    }
    const std::string mode = argv[3];
    const std::string engram_list = argv[2], first_engram = engram_list.substr(0, engram_list.find(','));
    if (!fs::exists(argv[1]) || !fs::exists(first_engram)) {
        std::println("model {} or Engram tables {} not found: skipped", argv[1], argv[2]);
        return 77;
    }
    const std::string dspark = argc > 4 ? argv[4] : "";
    const bool have_dspark =
        !dspark.empty() && (fs::is_regular_file(dspark) || fs::exists(fs::path(dspark) / "dspark.json"));
    if (mode == "dspark" && !have_dspark) {
        std::println("no drafter: skipped");
        return 77;
    }
    auto m = mako::gguf::ModelFiles::open(argv[1]);
    if (!m || !mako::dsv41::Engram::add_files(*m, argv[2]) || !mako::dsv41::Engram::add_named(*m, argv[1])) {
        std::println(stderr, "cannot open the model files");
        return 1;
    }
    auto cfg = mako::dsv41::Config::load(*m);
    if (!cfg) {
        std::println(stderr, "{}", cfg.error());
        return 1;
    }
    mako::mtl::Context ctx;
    mako::dsv41::Options opts;
    const bool long_prompt = mode == "long" || mode == "long_noskip";
    opts.max_ctx = long_prompt ? 25600 : 4096;
    opts.prefill_exact_tail = long_prompt ? 1024 : 4096; // the checked positions (all of a short prompt)
    if (mode == "q6k")
        opts.dense_quant = mako::gguf::Type::Q6_K;
    if (mode == "dspark" || (mode == "pool" && have_dspark))
        opts.dspark = dspark;
    mako::dsv41::Engine engine(*m, *cfg, opts, ctx);
    const size_t V = cfg->n_vocab;
    std::println("{}", mode);

    if (mode == "prefill" || mode == "short" || mode == "penalty" || mode == "q6k") {
        const auto ids = read_ids(kData / "ds41_short_ids.txt");
        RefTopK ref;
        if (ids.empty() || !load_ref(kData / "ds41_short_ref.bin", ref) || ref.positions != ids.size()) {
            std::println(stderr, "missing or mismatched ds41_short data");
            return 1;
        }
        constexpr uint32_t kFewSteps = 300;
        // The first n positions step by step; the misses a step over the first kFewSteps.
        auto steps = [&](float penalty, uint32_t n) {
            engine.reset();
            engine.set_miss_penalty(penalty);
            Parity p{ref};
            uint64_t misses = 0;
            for (uint32_t t = 0; t < n; ++t) {
                const auto& lg = engine.step(ids[t]);
                if (t < kFewSteps)
                    misses += engine.last_step().misses;
                p.add(t, lg.data(), V);
            }
            return std::pair{p, double(misses) / double(std::min(n, kFewSteps))};
        };
        auto prefill = [&]() {
            engine.reset();
            Parity q{ref};
            engine.set_logits_sink([&](uint32_t pos, const float* lg) { q.add(pos, lg, V); });
            engine.prefill(ids);
            engine.set_logits_sink({});
            return q;
        };
        const uint32_t all = uint32_t(ids.size());
        if (mode == "prefill" || mode == "short") {
            // Measured when set (full-vocabulary KL): steps 0.00572 / 98.2%, prefill 0.0061.
            if (mode == "short") {
                const auto [p, misses] = steps(0, all);
                p.check_limits("decode steps vs reference", 0.0075, 0.97);
            }
            prefill().check_limits("prefill vs reference", 0.0080, 0.97);
        } else if (mode == "penalty") {
            // Measured when set: KL 0.0081 / 97.7%, misses 11.8 -> 4.6 a step.
            const auto [base, base_misses] = steps(0, kFewSteps);
            const auto [pen, pen_misses] = steps(0.1f, all);
            pen.check_limits("miss penalty 0.1 vs reference", 0.0105, 0.965);
            check(pen_misses < 0.7 * base_misses,
                  std::format("miss penalty 0.1: {:.1f} misses a step over the first {}, {:.1f} without", pen_misses,
                              kFewSteps, base_misses));
        } else {
            // Measured when set: the first 300 steps KL 0.0161 / 95.7% (all 1300: 0.0068 / 98.2%), prefill 0.0069 /
            // 98.5%.
            const auto [p, misses] = steps(0, kFewSteps);
            p.check_limits(std::format("dense Q6_K, the first {} steps vs reference", kFewSteps), 0.021, 0.94,
                           kFewSteps);
            prefill().check_limits("dense Q6_K prefill vs reference", 0.0092, 0.965);
        }
    } else if (mode == "long" || mode == "long_noskip") {
        const auto ids = read_ids(kData / "ds41_long_ids.txt");
        RefTopK ref;
        if (ids.empty() || !load_ref(kData / "ds41_long_ref.bin", ref) || ref.positions >= ids.size()) {
            std::println(stderr, "missing or mismatched ds41_long data");
            return 1;
        }
        const uint32_t from = uint32_t(ids.size() - ref.positions);
        // Measured when set (full-vocabulary KL): prefill 0.0102 / 96.9%, steps 0.0093 / 97.3%.
        for (const bool skip : {mode == "long"}) {
            engine.reset();
            engine.set_prefill_skip(skip);
            Parity p{ref, from};
            engine.set_logits_sink([&](uint32_t pos, const float* lg) { p.add(pos, lg, V); });
            const auto t0 = std::chrono::steady_clock::now();
            engine.prefill(ids);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            engine.set_logits_sink({});
            p.check_limits(std::format("prefill of {} tokens ({}, {:.1f} s) vs reference at {}..", ids.size(),
                                       skip ? "early rows skip layers" : "every row", s, from),
                           0.0130, 0.955);
        }
        if (mode == "long") {
            engine.set_prefill_skip(true);
            engine.reset();
            engine.prefill(std::span<const int32_t>(ids).first(from));
            Parity q{ref, from};
            for (uint32_t t = from; t < ids.size(); ++t)
                q.add(t, engine.step(ids[t]).data(), V);
            q.check_limits(std::format("decode steps after a {}-token prefill vs reference", from), 0.0125, 0.96);
        }
    } else if (mode == "dspark") {
        const auto ids = read_ids(kData / "ds41_short_ids.txt");
        const std::vector<int32_t> prompt(ids.begin(), ids.begin() + 300);
        mako::gen::GenerateParams gp;
        gp.sampling.temperature = 0;
        gp.max_tokens = 96;
        auto run = [&](bool spec) {
            engine.reset();
            mako::gen::Session session(engine);
            gp.speculative = spec;
            return session.generate(prompt, gp);
        };
        const auto plain = run(false), drafted = run(true);
        check(drafted.tokens == plain.tokens,
              std::format("greedy tokens with drafts equal those without ({} tokens)", plain.tokens.size()));
        check(drafted.drafts > 0 && drafted.accepted * 4 >= drafted.drafts,
              std::format("drafts kept: {} of {}", drafted.accepted, drafted.drafts));
    } else if (mode == "lookup") {
        // The prose's first 300 tokens, then its first 120 again: the model goes on repeating, and the lookup
        // drafts the repeat from the context.
        const auto ids = read_ids(kData / "ds41_short_ids.txt");
        std::vector<int32_t> prompt(ids.begin(), ids.begin() + 300);
        prompt.insert(prompt.end(), ids.begin() + 1, ids.begin() + 121);
        mako::gen::GenerateParams gp;
        gp.sampling.temperature = 0;
        gp.max_tokens = 96;
        auto run = [&](uint32_t match) {
            engine.reset();
            mako::gen::Session session(engine);
            gp.lookup_match = match;
            auto r = session.generate(prompt, gp);
            std::println("  lookup_match {}: {} tokens in {:.0f} ms, {} drafts ({} from the context), {} kept ({} of the "
                         "context's)",
                         match, r.tokens.size(), r.decode_ms, r.drafts, r.lookup_drafts, r.accepted, r.lookup_accepted);
            return r;
        };
        const auto plain = run(0), drafted = run(4);
        check(drafted.tokens == plain.tokens,
              std::format("greedy tokens with context drafts equal those without ({} tokens)", plain.tokens.size()));
        check(drafted.lookup_drafts > 0 && drafted.lookup_accepted * 2 >= drafted.lookup_drafts,
              std::format("context drafts kept: {} of {}", drafted.lookup_accepted, drafted.lookup_drafts));
        // The repeat covers most of the reply: drafts from the context carry at least half of its tokens.
        check(drafted.lookup_accepted * 2 >= drafted.tokens.size(),
              std::format("{} of {} tokens came as context drafts", drafted.lookup_accepted, drafted.tokens.size()));
    } else if (mode == "pool") {
        const auto long_ids = read_ids(kData / "ds41_long_ids.txt"), short_ids = read_ids(kData / "ds41_short_ids.txt");
        const std::vector<int32_t> a(long_ids.begin(), long_ids.begin() + 3000), b(short_ids.begin(), short_ids.begin() + 600);
        struct Turn {
            std::vector<int32_t> tokens;
            uint64_t hash = 0;
            uint32_t reused = 0, switches = 0;
            size_t conv = 0;
        };
        auto params = [&](uint64_t& hash) {
            mako::gen::GenerateParams gp;
            gp.sampling.temperature = 0;
            gp.max_tokens = 48;
            gp.prefill_piece = 1024;
            gp.forced = [&hash, V](const float* l) {
                const auto* p = reinterpret_cast<const unsigned char*>(l);
                for (size_t i = 0; i < V * 4; ++i)
                    hash = (hash ^ p[i]) * 1099511628211ull;
                return -1;
            };
            return gp;
        };
        auto second = [&](std::vector<int32_t> p, const std::vector<int32_t>& out) {
            p.insert(p.end(), out.begin(), out.end());
            p.insert(p.end(), short_ids.begin() + 600, short_ids.begin() + 640);
            return p;
        };
        auto converse = [&](const std::vector<int32_t>& first, auto&& run) {
            std::array<Turn, 2> t;
            t[0] = run(first);
            t[1] = run(second(first, t[0].tokens));
            return t;
        };
        auto alone = [&](const std::vector<int32_t>& first) {
            engine.reset();
            mako::gen::Session session(engine);
            return converse(first, [&](const std::vector<int32_t>& prompt) {
                Turn t;
                t.hash = 1469598103934665603ull;
                const auto r = session.generate(prompt, params(t.hash));
                t.tokens = r.tokens;
                t.reused = r.reused_tokens;
                return t;
            });
        };
        const auto want_a = alone(a), want_b = alone(b);
        mako::gen::SessionPool pool(engine, 64ull << 30, 16, std::chrono::milliseconds(0));
        auto pooled = [&](const std::vector<int32_t>& first) {
            return converse(first, [&](const std::vector<int32_t>& prompt) {
                Turn t;
                t.hash = 1469598103934665603ull;
                mako::gen::GenerateResult r;
                mako::gen::SessionPool::Pick pick;
                pool.generate(prompt, params(t.hash), {}, r, pick);
                t.tokens = r.tokens;
                t.reused = r.reused_tokens;
                t.switches = pick.switches;
                t.conv = pick.index;
                return t;
            });
        };
        std::array<Turn, 2> got_a, got_b;
        {
            std::jthread ta([&] { got_a = pooled(a); });
            std::jthread tb([&] { got_b = pooled(b); });
        }
        for (const auto& [name, got, want] : {std::tuple{"A", &got_a, &want_a}, std::tuple{"B", &got_b, &want_b}})
            for (int i = 0; i < 2; ++i)
                check((*got)[i].tokens == (*want)[i].tokens && (*got)[i].hash == (*want)[i].hash &&
                          (*got)[i].reused == (*want)[i].reused,
                      std::format("{} turn {}{}: tokens {}, logits {}, {} reused (alone {}), {} switches", name, i + 1,
                                  engine.has_drafter() ? " (drafter on)" : "",
                                  (*got)[i].tokens == (*want)[i].tokens ? "the same" : "differ",
                                  (*got)[i].hash == (*want)[i].hash ? "bit for bit" : "differ", (*got)[i].reused,
                                  (*want)[i].reused, (*got)[i].switches));
        check(got_a[0].conv == got_a[1].conv && got_b[0].conv == got_b[1].conv && got_a[0].conv != got_b[0].conv &&
                  got_a[0].switches + got_a[1].switches + got_b[0].switches + got_b[1].switches > 0,
              "each conversation keeps its session, and the two took turns");
        // A conversation sharing the first one's start forks from its checkpoint at the fork point: the tokens and
        // logits of a fresh read.
        {
            const size_t shared = 2000;
            std::vector<int32_t> fb(long_ids.begin(), long_ids.begin() + shared);
            fb.insert(fb.end(), short_ids.begin(), short_ids.begin() + 300);
            auto fparams = [&](uint64_t& hash) {
                auto gp = params(hash);
                gp.fork_point = shared;
                return gp;
            };
            uint64_t want_hash = 1469598103934665603ull, h = 0;
            engine.reset();
            mako::gen::Session fresh_b(engine);
            const auto want = fresh_b.generate(fb, fparams(want_hash));
            mako::gen::SessionPool fp(engine, 64ull << 30);
            mako::gen::GenerateResult ra, rb;
            mako::gen::SessionPool::Pick pa, pb;
            fp.generate(a, fparams(h), {}, ra, pa);
            h = 1469598103934665603ull;
            fp.generate(fb, fparams(h), {}, rb, pb);
            check(pb.forked && pb.forked_from == pa.index && rb.reused_tokens == shared && rb.tokens == want.tokens &&
                      h == want_hash,
                  std::format("a conversation sharing {} tokens forks from the first ({} reused), tokens {}, logits {}",
                              shared, rb.reused_tokens, rb.tokens == want.tokens ? "the same" : "differ",
                              h == want_hash ? "bit for bit" : "differ"));
        }
    } else {
        std::println(stderr, "unknown mode {}", mode);
        return 2;
    }
    std::println("{}", failures ? std::format("{} FAILED", failures) : "all passed");
    return failures ? 1 : 0;
}
