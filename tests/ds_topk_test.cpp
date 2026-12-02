// ds_topk (the attention indexer's selection) against a CPU reference: the k largest values' indices in increasing
// order, values equal to the k-th largest taken in index order, NaN lowest, and the kept flags. Random values, heavy
// ties, mostly masked (-inf) rows, NaNs, all equal, block counts with flags, a fixed count a token, several tokens a
// dispatch.
//   ds_topk_test
#include "mtl/context.hpp"
#include "mtl/embedded.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <print>
#include <random>
#include <string>
#include <vector>

namespace {

struct TopkArgs {
    uint32_t stride, k, ids_stride, flags_stride, pos0, t0, ratio, block;
};

uint32_t fkey(float f)
{
    if (std::isnan(f))
        return 0;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

std::vector<int32_t> reference(const float* v, uint32_t n, uint32_t k)
{
    std::vector<int32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return fkey(v[a]) > fkey(v[b]); });
    idx.resize(k);
    std::ranges::sort(idx);
    return idx;
}

enum class Fill { random, ties, masked, nans, equal };

} // namespace

int main()
{
    mako::mtl::Context ctx;
    auto lib = ctx.load(mako::mtl::kernels_metallib());
    auto pso = ctx.pipeline(lib.get(), "ds_topk");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    int failures = 0, cases = 0;
    auto buffer = [&](uint64_t bytes) {
        return mako::mtl::Ref<MTL::Buffer>(ctx.device()->newBuffer(bytes, MTL::ResourceStorageModeShared));
    };
    // rows: the first token's visible rows (token t sees rows + t at ratio 1); block > 1: counts are blocks.
    // fixed: every token has stride = rows values (TopkArgs ratio 0), as over the candidate rows.
    auto run = [&](const char* name, uint32_t rows, uint32_t k, uint32_t block, bool flags, Fill fill, uint32_t tokens,
                   bool fixed = false) {
        const uint32_t n_max = (rows + tokens - 1 + block - 1) / block, stride = fixed ? rows : n_max + 7;
        auto vb = buffer(uint64_t(tokens) * stride * 4), ib = buffer(uint64_t(tokens) * k * 4),
             fb = buffer(uint64_t(tokens) * stride + 16);
        auto* v = static_cast<float*>(vb->contents());
        for (uint64_t i = 0; i < uint64_t(tokens) * stride; ++i) {
            float x = nd(rng);
            switch (fill) {
            case Fill::random:
                break;
            case Fill::ties:
                x = std::round(x * 4.0f) / 4.0f;
                break;
            case Fill::masked:
                x = rng() % 10 ? -std::numeric_limits<float>::infinity() : x;
                break;
            case Fill::nans:
                x = rng() % 7 ? x : std::numeric_limits<float>::quiet_NaN();
                break;
            case Fill::equal:
                x = 1.5f;
                break;
            }
            v[i] = x;
        }
        std::memset(ib->contents(), 0xff, uint64_t(tokens) * k * 4);
        std::memset(fb->contents(), 0xee, uint64_t(tokens) * stride + 16);
        const TopkArgs ta{stride, k, k, flags ? stride : 0u, rows - 1, 0, fixed ? 0u : 1u, block};
        auto* cb = ctx.queue()->commandBuffer();
        auto* enc = cb->computeCommandEncoder();
        enc->setComputePipelineState(pso.get());
        enc->setBuffer(vb.get(), 0, 0);
        enc->setBuffer(ib.get(), 0, 1);
        enc->setBuffer(fb.get(), 0, 2);
        enc->setBytes(&ta, sizeof(ta), 3);
        enc->dispatchThreadgroups(MTL::Size(tokens, 1, 1), MTL::Size(1024, 1, 1));
        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        for (uint32_t t = 0; t < tokens; ++t) {
            ++cases;
            const uint32_t n = fixed ? rows : (rows + t + block - 1) / block;
            const float* vt = v + uint64_t(t) * stride;
            const int32_t* got = static_cast<const int32_t*>(ib->contents()) + uint64_t(t) * k;
            const uint8_t* fl = static_cast<const uint8_t*>(fb->contents()) + uint64_t(t) * stride;
            std::string err;
            if (n <= k) {
                if (got[0] != -1)
                    err = "wrote ids though n <= k";
            } else {
                const auto want = reference(vt, n, k);
                for (uint32_t j = 0; j < k && err.empty(); ++j)
                    if (got[j] != want[j])
                        err = std::format("ids[{}] = {}, want {}", j, got[j], want[j]);
                if (flags && err.empty()) {
                    std::vector<uint8_t> kept(n, 0);
                    for (const int32_t i : want)
                        kept[size_t(i)] = 1;
                    for (uint32_t i = 0; i < n && err.empty(); ++i)
                        if (fl[i] != kept[i])
                            err = std::format("flags[{}] = {}, want {}", i, fl[i], kept[i]);
                }
            }
            if (!err.empty()) {
                ++failures;
                std::println("{} rows {} k {} block {} token {}: {} (FAIL)", name, rows, k, block, t, err);
            }
        }
    };
    for (const uint32_t rows : {600u, 8192u, 8193u, 12000u, 16384u, 16385u, 20000u, 50000u, 187000u, 524288u}) {
        run("random", rows, 512, 1, false, Fill::random, 3);
        run("ties", rows, 512, 1, false, Fill::ties, 2);
        run("masked", rows, 512, 1, false, Fill::masked, 2);
        run("nans", rows, 512, 1, false, Fill::nans, 2);
        run("flags", rows, 512, 1, true, Fill::random, 2);
    }
    for (const uint32_t rows : {20000u, 187000u})
        run("equal", rows, 512, 1, true, Fill::equal, 1);
    for (const uint32_t rows : {16000u, 17000u, 187000u, 400000u}) {
        run("blocks", rows, 2048, 8, true, Fill::random, 2);
        run("blocks ties", rows, 2048, 8, true, Fill::ties, 2);
    }
    for (const Fill f : {Fill::random, Fill::masked, Fill::ties})
        run("fixed", 16384, 512, 1, false, f, 4, true);
    for (const uint32_t k : {1u, 64u, 1024u})
        run("k", 100000, k, 1, true, Fill::random, 2);
    // Speed: 8 tokens a dispatch (a decode step's drafts), as an index layer at 375k context sees them.
    for (const auto& [name, fill] : {std::pair{"random", Fill::random}, std::pair{"masked", Fill::masked}}) {
        const uint32_t rows = 187000, k = 512, tokens = 8, stride = rows + tokens + 7;
        auto vb = buffer(uint64_t(tokens) * stride * 4), ib = buffer(uint64_t(tokens) * k * 4), fb = buffer(16);
        auto* v = static_cast<float*>(vb->contents());
        for (uint64_t i = 0; i < uint64_t(tokens) * stride; ++i)
            v[i] = fill == Fill::masked && rng() % 10 ? -std::numeric_limits<float>::infinity() : nd(rng);
        const TopkArgs ta{stride, k, k, 0, rows - 1, 0, 1, 1};
        constexpr int reps = 50;
        auto* cb = ctx.queue()->commandBuffer();
        auto* enc = cb->computeCommandEncoder();
        enc->setComputePipelineState(pso.get());
        enc->setBuffer(vb.get(), 0, 0);
        enc->setBuffer(ib.get(), 0, 1);
        enc->setBuffer(fb.get(), 0, 2);
        enc->setBytes(&ta, sizeof(ta), 3);
        for (int r = 0; r < reps; ++r)
            enc->dispatchThreadgroups(MTL::Size(tokens, 1, 1), MTL::Size(1024, 1, 1));
        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        std::println("speed, {} values {} of {} rows, {} tokens a dispatch: {:.1f} us a dispatch", name, k, rows,
                     tokens, (cb->GPUEndTime() - cb->GPUStartTime()) * 1e6 / reps);
    }
    std::println("ds_topk: {} of {} cases match the reference", cases - failures, cases);
    return failures ? 1 : 0;
}
