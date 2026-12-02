// ds_idx_score_mm (the indexer's scores with simdgroup matrices) against ds_idx_score and ds_idx_score_cand, bit
// for bit, on FP4 queries and keys with a power-of-two scale per 32 values (as the engine rounds them) whose scales
// spread widely, several tokens a dispatch, visible rows not a multiple of the tiles, candidate blocks (and a token
// with no more blocks than it keeps); then the speed of both at 187k rows.
//   ds_idx_score_test
#include "mtl/context.hpp"
#include "mtl/embedded.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <print>
#include <random>
#include <vector>

namespace {

struct IdxArgs {
    uint32_t dim, heads, stride, pos0, t0, ratio;
    float w_scale;
};
struct CandArgs {
    uint32_t dim, heads, pos0, t0, ratio, block, kblocks, k;
    float w_scale;
};
struct IdxMmArgs {
    uint32_t stride, pos0, t0, ratio, tokens, kblocks;
    float w_scale;
};

constexpr uint32_t D = 128, H = 32, ratio = 2;

} // namespace

int main()
{
    mako::mtl::Context ctx;
    auto lib = ctx.load(mako::mtl::kernels_metallib());
    auto full = ctx.pipeline(lib.get(), "ds_idx_score"), cand = ctx.pipeline(lib.get(), "ds_idx_score_cand"),
         mm = ctx.pipeline(lib.get(), "ds_idx_score_mm"), prep = ctx.pipeline(lib.get(), "ds_idx_q_prep");
    std::mt19937 rng(11);
    auto buffer = [&](uint64_t bytes) {
        return mako::mtl::Ref<MTL::Buffer>(ctx.device()->newBuffer(bytes, MTL::ResourceStorageModeShared));
    };
    // FP4 E2M1 values, a power-of-two scale per 32 (spread over 2^-30 .. 2^6).
    auto fp4 = [&](float* x, uint64_t count) {
        static constexpr float mag[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        for (uint64_t b = 0; b < count; b += 32) {
            const float s = std::ldexp(1.0f, int(rng() % 37) - 30);
            for (uint64_t i = b; i < b + 32; ++i)
                x[i] = (rng() & 1 ? -1.0f : 1.0f) * mag[rng() % 8] * s;
        }
    };
    int failures = 0;
    auto encode = [&](auto&& body) {
        auto* cb = ctx.queue()->commandBuffer();
        auto* enc = cb->computeCommandEncoder();
        body(enc);
        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        return (cb->GPUEndTime() - cb->GPUStartTime()) * 1e6;
    };
    // rows: the first token's visible rows; kblocks 0: every row, else candidate blocks of 8.
    auto check = [&](uint32_t rows, uint32_t tokens, uint32_t kblocks, int reps) {
        const uint32_t pos0 = rows * ratio - 1, n_max = (pos0 + tokens) / ratio;
        const uint32_t stride = kblocks ? kblocks * 8 : n_max;
        auto qb = buffer(uint64_t(tokens) * H * D * 4), wb = buffer(uint64_t(tokens) * H * 4),
             kb = buffer((uint64_t(n_max) + 16) * D * 4), cb = buffer(uint64_t(tokens) * std::max(kblocks, 1u) * 4),
             ref = buffer(uint64_t(tokens) * stride * 4), got = buffer(uint64_t(tokens) * stride * 4),
             qh = buffer(uint64_t(tokens) * H * D * 2), qe = buffer(uint64_t(tokens) * H * D / 32);
        fp4(static_cast<float*>(qb->contents()), uint64_t(tokens) * H * D);
        fp4(static_cast<float*>(kb->contents()), (uint64_t(n_max) + 16) * D);
        std::normal_distribution<float> nd;
        for (uint64_t i = 0; i < uint64_t(tokens) * H; ++i)
            static_cast<float*>(wb->contents())[i] = nd(rng);
        for (uint32_t t = 0; kblocks && t < tokens; ++t) {
            const uint32_t nb = ((pos0 + t + 1) / ratio + 7) / 8;
            std::vector<int32_t> all(nb);
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), rng);
            all.resize(std::min(nb, kblocks));
            std::ranges::sort(all);
            if (nb > kblocks && std::ranges::find(all, int32_t(nb - 1)) == all.end())
                all.back() = int32_t(nb - 1), std::ranges::sort(all); // the last block is always kept
            std::memcpy(static_cast<int32_t*>(cb->contents()) + uint64_t(t) * kblocks, all.data(), all.size() * 4);
        }
        std::memset(ref->contents(), 0x7f, uint64_t(tokens) * stride * 4);
        std::memset(got->contents(), 0x7f, uint64_t(tokens) * stride * 4);
        const float ws = 1.0f / std::sqrt(float(D * H));
        // Each kernel's batch twice, the second timed (the first brings the GPU's clock up).
        double old_us = 0, new_us = 0;
        for (int pass = 0; pass < 2; ++pass) {
        old_us = encode([&](MTL::ComputeCommandEncoder* enc) {
            for (int r = 0; r < reps; ++r) {
                if (kblocks) {
                    const CandArgs a{D, H, pos0, 0, ratio, 8, kblocks, 0, ws};
                    enc->setComputePipelineState(cand.get());
                    enc->setBuffer(qb.get(), 0, 0);
                    enc->setBuffer(wb.get(), 0, 1);
                    enc->setBuffer(kb.get(), 0, 2);
                    enc->setBuffer(ref.get(), 0, 3);
                    enc->setBuffer(cb.get(), 0, 4);
                    enc->setBytes(&a, sizeof(a), 5);
                    enc->dispatchThreads(MTL::Size(uint64_t(stride) * 32, tokens, 1), MTL::Size(256, 1, 1));
                } else {
                    const IdxArgs a{D, H, stride, pos0, 0, ratio, ws};
                    enc->setComputePipelineState(full.get());
                    enc->setBuffer(qb.get(), 0, 0);
                    enc->setBuffer(wb.get(), 0, 1);
                    enc->setBuffer(kb.get(), 0, 2);
                    enc->setBuffer(ref.get(), 0, 3);
                    enc->setBytes(&a, sizeof(a), 4);
                    enc->dispatchThreads(MTL::Size(uint64_t(stride) * 32, tokens, 1), MTL::Size(256, 1, 1));
                }
            }
        }) / reps;
        new_us = encode([&](MTL::ComputeCommandEncoder* enc) {
            const IdxMmArgs a{stride, pos0, 0, ratio, tokens, kblocks, ws};
            for (int r = 0; r < reps; ++r) {
                enc->setComputePipelineState(prep.get());
                enc->setBuffer(qb.get(), 0, 0);
                enc->setBuffer(qh.get(), 0, 1);
                enc->setBuffer(qe.get(), 0, 2);
                enc->dispatchThreads(MTL::Size(uint64_t(tokens) * H * D, 1, 1), MTL::Size(256, 1, 1));
                enc->memoryBarrier(MTL::BarrierScopeBuffers);
                enc->setComputePipelineState(mm.get());
                enc->setBuffer(qh.get(), 0, 0);
                enc->setBuffer(qe.get(), 0, 1);
                enc->setBuffer(wb.get(), 0, 2);
                enc->setBuffer(kb.get(), 0, 3);
                enc->setBuffer(got.get(), 0, 4);
                enc->setBuffer(cb.get(), 0, 5);
                enc->setBytes(&a, sizeof(a), 6);
                enc->dispatchThreadgroups(MTL::Size((stride + 63) / 64, 1, 1), MTL::Size(128, 1, 1));
            }
        }) / reps;
        }
        uint64_t diff = 0, first = ~0ull;
        for (uint32_t t = 0; t < tokens; ++t) {
            const uint32_t m = kblocks ? kblocks * 8 : (pos0 + t + 1) / ratio;
            const auto* r = static_cast<const uint32_t*>(ref->contents()) + uint64_t(t) * stride;
            const auto* g = static_cast<const uint32_t*>(got->contents()) + uint64_t(t) * stride;
            for (uint32_t e = 0; e < m; ++e)
                if (r[e] != g[e]) {
                    diff += 1;
                    first = std::min<uint64_t>(first, uint64_t(t) * stride + e);
                }
        }
        failures += diff != 0;
        std::println("rows {} tokens {} {}: {} ({:.1f} -> {:.1f} us a dispatch)", rows, tokens,
                     kblocks ? std::format("candidates {}", kblocks) : std::string("every row"),
                     diff ? std::format("{} scores differ, first at {} (FAIL)", diff, first) : "bit-identical", old_us,
                     new_us);
    };
    for (const uint32_t rows : {600u, 1001u, 4096u, 33333u})
        for (const uint32_t tokens : {1u, 5u})
            check(rows, tokens, 0, 20);
    check(16000, 3, 2048, 20); // no more blocks than kept: every row
    check(33333, 5, 2048, 20);
    check(187000, 1, 0, 20);
    check(187000, 8, 0, 10);
    check(187000, 8, 2048, 20);
    check(33333, 64, 0, 3); // a prefill group
    check(33333, 64, 2048, 3);
    return failures ? 1 : 0;
}
