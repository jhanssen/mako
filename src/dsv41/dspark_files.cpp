#include "dsv41/dspark_files.hpp"

#include <glaze/glaze.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <tuple>

namespace mako::dsv41 {

// dspark.json: [name, dtype, offset, bytes, shape (outermost first)] per tensor of dspark.bin.
struct DsparkIndex {
    std::vector<std::tuple<std::string, std::string, uint64_t, uint64_t, std::vector<uint64_t>>> tensors;
};

DrafterTensors read_dspark_index(const std::filesystem::path& index)
{
    std::string text;
    {
        std::ifstream in(index, std::ios::binary);
        if (!in)
            throw std::runtime_error(std::format("cannot open {}", index.string()));
        text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    DsparkIndex idx;
    if (auto ec = glz::read<glz::opts{.error_on_unknown_keys = false}>(idx, text))
        throw std::runtime_error(std::format("{}: {}", index.string(), glz::format_error(ec, text)));
    DrafterTensors t;
    for (const auto& [name, dtype, off, bytes, shape] : idx.tensors) {
        gguf::Type type;
        if (dtype == "F32")
            type = gguf::Type::F32;
        else if (dtype == "BF16")
            type = gguf::Type::BF16;
        else if (dtype == "Q8_0")
            type = gguf::Type::Q8_0;
        else if (dtype == "MXFP4")
            type = gguf::Type::MXFP4;
        else
            throw std::runtime_error(std::format("{}: {} has type {}", index.string(), name, dtype));
        t[name] = {type, off, bytes, {shape.rbegin(), shape.rend()}};
    }
    return t;
}

DrafterTensors read_dspark_gguf(const std::string& path, const DrafterShape& D)
{
    auto f = gguf::File::open(path);
    if (!f)
        throw std::runtime_error(f.error());
    if (f->get_string("general.architecture") != "dflash")
        throw std::runtime_error(path + ": not a DSpark drafter (architecture dflash)");
    auto expect = [&](const char* key, int64_t want) {
        const auto v = f->get_int(key);
        if (v != want)
            throw std::runtime_error(std::format("{}: {} is {}, mako's drafter has {}", path, key,
                                                 v ? std::to_string(*v) : "missing", want));
    };
    expect("dflash.block_count", D.blocks);
    expect("dflash.block_size", D.rows);
    expect("dflash.expert_count", D.experts);
    expect("dflash.expert_used_count", D.used);
    expect("dflash.embedding_length", D.n_embd);
    expect("dflash.attention.sliding_window", D.window);
    expect("tokenizer.ggml.mask_token_id", D.noise);
    const auto* targets = f->find("dflash.target_layers");
    const auto* ta = targets ? std::get_if<gguf::Array>(targets) : nullptr;
    bool ok = ta && ta->items.size() == D.targets.size();
    for (size_t i = 0; ok && i < D.targets.size(); ++i) {
        const auto* u = std::get_if<uint64_t>(&ta->items[i]);
        const auto* s = std::get_if<int64_t>(&ta->items[i]);
        ok = (u && *u == D.targets[i]) || (s && *s == int64_t(D.targets[i]));
    }
    if (!ok)
        throw std::runtime_error(path + ": dflash.target_layers differ from the layers mako's drafter reads");

    DrafterTensors t;
    std::set<std::string> used;
    auto take = [&](const std::string& name) -> const gguf::Tensor& {
        const auto* x = f->tensor(name);
        if (!x)
            throw std::runtime_error(std::format("{}: no tensor {}", path, name));
        used.insert(name);
        return *x;
    };
    auto plain = [&](const std::string& from, const std::string& to) {
        const auto& x = take(from);
        if (x.type != gguf::Type::F32 && x.type != gguf::Type::BF16)
            throw std::runtime_error(std::format("{}: {} has type {}", path, from, gguf::traits(x.type).name));
        t[to] = {x.type, x.offset, x.bytes, x.dims};
    };
    auto dense = [&](const std::string& from, const std::string& to) {
        const auto& x = take(from);
        if (x.type != gguf::Type::BF16 || x.dims.size() != 2 || x.dims[0] % 32)
            throw std::runtime_error(std::format("{}: {} is not a BF16 matrix", path, from));
        t[to] = {gguf::Type::Q8_0, x.offset, x.bytes, x.dims, true};
    };
    for (uint32_t b = 0; b < D.blocks; ++b) {
        const std::string s = std::format("blk.{}.", b), d = std::format("mtp.{}.", b);
        plain(s + "attn_sinks.weight", d + "attn.attn_sink");
        plain(s + "attn_kv_a_norm.weight", d + "attn.kv_norm.weight");
        plain(s + "attn_q_a_norm.weight", d + "attn.q_norm.weight");
        dense(s + "attn_kv.weight", d + "attn.wkv.weight");
        dense(s + "attn_output_a.weight", d + "attn.wo_a.weight");
        dense(s + "attn_output_b.weight", d + "attn.wo_b.weight");
        dense(s + "attn_q_a.weight", d + "attn.wq_a.weight");
        dense(s + "attn_q_b.weight", d + "attn.wq_b.weight");
        plain(s + "attn_norm.weight", d + "attn_norm.weight");
        plain(s + "exp_probs_b.bias", d + "ffn.gate.bias");
        plain(s + "ffn_gate_inp.weight", d + "ffn.gate.weight");
        dense(s + "ffn_gate_shexp.weight", d + "ffn.shared_experts.w1.weight");
        dense(s + "ffn_down_shexp.weight", d + "ffn.shared_experts.w2.weight");
        dense(s + "ffn_up_shexp.weight", d + "ffn.shared_experts.w3.weight");
        plain(s + "ffn_norm.weight", d + "ffn_norm.weight");
        for (const char* hc : {"hc_attn_base", "hc_attn_fn", "hc_attn_scale", "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"})
            plain(s + hc + ".weight", d + hc);
        const std::pair<const char*, const char*> parts[] = {
            {"ffn_gate_exps", "w1"}, {"ffn_up_exps", "w3"}, {"ffn_down_exps", "w2"}};
        for (const auto& [from, to] : parts) {
            const auto& x = take(s + from + ".weight");
            if (x.type != gguf::Type::MXFP4 || x.dims.size() != 3 || x.dims[2] != D.experts)
                throw std::runtime_error(std::format("{}: {}{} is not {} stacked MXFP4 experts", path, s, from,
                                                     D.experts));
            const uint64_t bytes = x.bytes / x.dims[2];
            for (uint64_t e = 0; e < x.dims[2]; ++e)
                t[std::format("{}ffn.experts.{}.{}.weight", d, e, to)] = {x.type, x.offset + e * bytes, bytes,
                                                                          {x.dims[0], x.dims[1]}};
        }
    }
    dense("fc.weight", "mtp.0.main_proj.weight");
    plain("enc.output_norm.weight", "mtp.0.main_norm.weight");
    plain("output_norm.weight", "mtp.2.norm.weight");
    plain("markov_w1.weight", "mtp.2.markov_head.embed.weight");
    plain("markov_w2.weight", "mtp.2.markov_head.head.weight");
    plain("conf_proj.weight", "mtp.2.confidence_head.proj.weight");
    for (const auto& x : f->tensors())
        if (!used.count(x.name))
            throw std::runtime_error(std::format("{}: tensor {} has no place in mako's drafter", path, x.name));
    return t;
}

void bf16_to_q8_0(const uint16_t* src, std::byte* dst, uint64_t n)
{
    for (uint64_t b = 0; b < n / 32; ++b) {
        float x[32], amax = 0;
        for (int i = 0; i < 32; ++i) {
            const uint32_t u = uint32_t(src[b * 32 + i]) << 16;
            std::memcpy(&x[i], &u, 4);
            amax = std::max(amax, std::fabs(x[i]));
        }
        const float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
        const _Float16 h = _Float16(d);
        std::byte* o = dst + b * 34;
        std::memcpy(o, &h, 2);
        for (int i = 0; i < 32; ++i)
            o[2 + i] = std::byte(uint8_t(int8_t(std::lround(x[i] * id))));
    }
}

} // namespace mako::dsv41
