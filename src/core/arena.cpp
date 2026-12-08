#include "core/arena.hpp"

#include "gguf/read_pool.hpp"
#include "log/log.hpp"

#include <mach/mach.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <functional>
#include <condition_variable>
#include <exception>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace mako::core {

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint64_t kPage = 16384;
constexpr int kReaders = 8;              // reads in flight: the SSD's plateau needs 4-8 at 1 MiB
constexpr uint64_t kReadChunk = 1 << 20; // a miss's parts are read in chunks of this size

uint64_t round_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// mlock in bounded pieces: one call over tens of GB is long, uninterruptible VM work and fails without saying
// where. On failure the locked part is unlocked again; returns errno or 0.
int lock_chunked(void* mem, uint64_t size)
{
    constexpr uint64_t kPiece = 256ull << 20;
    auto* p = static_cast<char*>(mem);
    for (uint64_t off = 0; off < size; off += kPiece) {
        if (::mlock(p + off, std::min(kPiece, size - off)) != 0) {
            const int err = errno;
            if (off)
                ::munlock(p, off);
            return err;
        }
    }
    return 0;
}

uint64_t sysctl_u64(const char* name)
{
    uint64_t v = 0; // a 4-byte value fills the low half
    size_t len = sizeof(v);
    if (::sysctlbyname(name, &v, &len, nullptr, 0) != 0)
        return 0;
    return v;
}

} // namespace

// Persistent reader threads; run() hands them tasks 0..n-1 and returns when all are done.
MemInfo query_memory(uint64_t working_set)
{
    MemInfo m;
    m.phys = double(sysctl_u64("hw.memsize"));
    m.working_set = double(working_set);
    const uint64_t page = sysctl_u64("vm.pagesize");
    // The unit of vm_page_filecache_min is not documented; reading it as pages of vm.pagesize gives the larger floor.
    m.filecache_min = double(sysctl_u64("vm.vm_page_filecache_min") * page);

    task_vm_info_data_t vi{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vi), &count) == KERN_SUCCESS)
        m.footprint = double(vi.phys_footprint);

    vm_statistics64_data_t vs{};
    count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vs), &count) == KERN_SUCCESS) {
        const double clean = std::min<double>(double(vs.inactive_count) + vs.speculative_count, vs.external_page_count);
        // free_count includes the speculative pages, which clean counts.
        m.available = (double(vs.free_count) - vs.speculative_count + vs.purgeable_count + clean) * double(page);
        m.pageable = (double(vs.active_count) + vs.inactive_count + vs.free_count) * double(page);
    }
    return m;
}

LockedMemory::LockedMemory(uint64_t bytes)
{
    if (!bytes)
        return;
    void* mem = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (mem == MAP_FAILED)
        throw std::runtime_error(std::format("mmap {:.1f} GB: {}", bytes / 1e9, std::strerror(errno)));
    if (const int err = lock_chunked(mem, bytes)) {
        ::munmap(mem, bytes);
        throw std::runtime_error(std::format("locking {:.1f} GB failed: {}", bytes / 1e9, std::strerror(err)));
    }
    mem_ = mem;
    bytes_ = bytes;
}

LockedMemory::~LockedMemory()
{
    if (mem_) {
        ::munlock(mem_, bytes_);
        ::munmap(mem_, bytes_);
    }
}

double arena_budget(const MemInfo& m)
{
    constexpr double GB = 1e9;
    const double keep = std::max(7 * GB, 0.15 * m.phys);
    double leave = keep;
    // 96 GB and up: a quarter of RAM (stress-tested on 128 GB: a 90 GB arena with 160 GB written beside it kept 22 GB
    // available, no swapping); smaller Macs keep the earlier 40% (untested lower).
    if (m.phys >= 96 * GB)
        leave = std::max(leave, 0.25 * m.phys);
    else if (m.phys >= 64 * GB)
        leave = std::max(leave, 0.40 * m.phys);
    const double cap = std::min(m.working_set, m.phys - leave);
    const double gpu = m.working_set - m.footprint - 1 * GB;
    const double ram = m.available - keep;
    double budget = std::min({gpu, ram, cap - m.footprint});
    if (m.phys >= 64 * GB) {
        // The kernel sets the file-cache floor to 10/27 of the pageable pages, but only while its pageout scan runs,
        // so the sysctl holds whatever the last shortage left. Predict it for after the budget is wired instead:
        // budget <= phys - footprint - 12 GB - (pageable - budget) * r. The pageable pages bound the sysctl, so a
        // value above 10/27 of RAM means a smaller divisor.
        const double r = std::max(10.0 / 27.0, m.filecache_min / m.phys);
        budget = std::min(budget, (m.phys - m.footprint - 12 * GB - m.pageable * r) / (1 - r));
    }
    return std::max(1 * GB, budget);
}

ExpertArena::ExpertArena(MTL::Device* dev, uint64_t max_buffer, std::vector<LayerParts> layers, uint32_t n_expert,
                         uint32_t n_used, double budget_bytes, const std::vector<std::vector<uint64_t>>& counts,
                         double lendable_bytes, uint32_t step_experts)
    : layers_(std::move(layers)), regions_(layers_.size()), n_expert_(n_expert), dev_(dev),
      readers_(std::make_unique<gguf::ReadPool>(kReaders))
{
    const size_t nl = layers_.size();
    const uint64_t budget = uint64_t(std::max(0.0, budget_bytes));
    std::vector<uint64_t> slot_bytes(nl, 0);
    uint64_t per_slot = 0;
    for (size_t l = 0; l < nl; ++l) {
        for (const Part& p : layers_[l])
            slot_bytes[l] += round_up(p.bytes, kPage);
        per_slot += slot_bytes[l];
    }
    if (per_slot == 0)
        throw std::runtime_error("no MoE layers");
    slots_.assign(nl, 0);
    order_.assign(nl, {});
    usage_.assign(nl, std::vector<uint64_t>(n_expert, 0));
    evicted_at_.assign(nl, std::vector<uint64_t>(n_expert, 0));
    n_used_ = n_used;
    if (const char* p = std::getenv("MAKO_ARENA_TRACE"))
        trace_ = std::fopen(p, "wb");
    // The profile seeds the scores as if it were 128 steps of routing, so the session's own soon outweighs it.
    score_.assign(nl, std::vector<double>(n_expert, 0.0));
    for (size_t l = 0; l < nl && l < counts.size(); ++l)
        if (counts[l].size() == n_expert) {
            const double total = std::accumulate(counts[l].begin(), counts[l].end(), 0.0);
            for (uint32_t e = 0; e < n_expert; ++e)
                score_[l][e] = total > 0 ? 128.0 * n_used * double(counts[l][e]) / total : 0.0;
        }
    const bool profiled = std::ranges::any_of(counts, [&](const auto& c) { return c.size() == n_expert; });
    for (size_t l = 0; l < nl; ++l) {
        if (!slot_bytes[l])
            continue;
        order_[l].resize(n_expert);
        std::iota(order_[l].begin(), order_[l].end(), 0);
        if (l < counts.size() && counts[l].size() == n_expert)
            std::ranges::stable_sort(order_[l], [&](int a, int b) { return counts[l][a] > counts[l][b]; });
    }
    // Every MoE layer keeps the slots one step can route plus its share of the lendable ones.
    const uint32_t keep = std::min(n_expert, std::max(n_used, step_experts));
    const uint32_t want_lend = uint32_t(std::ceil(std::max(0.0, lendable_bytes) / double(per_slot)));
    const uint32_t floor_slots = std::min(n_expert, keep + want_lend);
    if (!profiled) {
        const uint32_t s = uint32_t(std::clamp<uint64_t>(budget / per_slot, keep, n_expert));
        for (size_t l = 0; l < nl; ++l)
            slots_[l] = slot_bytes[l] ? s : 0;
    } else {
        // Every MoE layer gets floor_slots, then the rest go to (layer, rank) by count per byte; a layer's ranks
        // are taken in order, since its counts only fall with rank.
        uint64_t used = 0;
        struct Cand {
            double value;
            uint32_t layer, rank;
        };
        std::vector<Cand> cands;
        for (size_t l = 0; l < nl; ++l) {
            if (!slot_bytes[l])
                continue;
            slots_[l] = floor_slots;
            used += uint64_t(floor_slots) * slot_bytes[l];
            for (uint32_t r = floor_slots; r < n_expert; ++r) {
                const uint64_t c = l < counts.size() && counts[l].size() == n_expert ? counts[l][order_[l][r]] : 0;
                cands.push_back({double(c) / double(slot_bytes[l]), uint32_t(l), r});
            }
        }
        std::ranges::stable_sort(cands, [](const Cand& a, const Cand& b) { return a.value > b.value; });
        std::vector<char> blocked(nl, 0);
        for (const Cand& c : cands) {
            if (blocked[c.layer] || c.rank != slots_[c.layer])
                continue;
            if (used + slot_bytes[c.layer] > budget) {
                blocked[c.layer] = 1;
                continue;
            }
            used += slot_bytes[c.layer];
            ++slots_[c.layer];
        }
    }
    // The last `lend` slots of every MoE layer are lendable, as long as `keep` others remain.
    uint32_t lend = want_lend;
    for (size_t l = 0; l < nl; ++l)
        if (slot_bytes[l])
            lend = std::min(lend, slots_[l] - keep);

    // Regions in order, each inside one chunk; a chunk is at most one Metal buffer.
    const uint64_t limit = max_buffer / kPage * kPage;
    std::vector<uint64_t> chunk_sizes{0};
    tails_.resize(layers_.size());
    std::vector<std::array<std::pair<size_t, uint64_t>, 3>> place(layers_.size()); // (chunk, offset)
    for (size_t l = 0; l < layers_.size(); ++l)
        for (int p = 0; p < 3; ++p) {
            const uint64_t stride = round_up(layers_[l][p].bytes, kPage);
            uint32_t main_slots = 0;
            if (slot_bytes[l]) {
                main_slots = slots_[l] - lend;
                regions_[l][p].split = lend ? main_slots : UINT32_MAX; // UINT32_MAX: no lendable slots
                regions_[l][p].tail_off = tails_[l].bytes;
                tails_[l].bytes += stride * lend;
                tail_bytes_ += stride * lend;
            }
            const uint64_t size = stride * main_slots;
            if (size == 0)
                continue;
            if (size > limit)
                throw std::runtime_error("expert region larger than the largest Metal buffer");
            if (chunk_sizes.back() + size > limit)
                chunk_sizes.push_back(0);
            place[l][p] = {chunk_sizes.size() - 1, chunk_sizes.back()};
            regions_[l][p].stride = stride;
            chunk_sizes.back() += size;
        }

    for (uint64_t size : chunk_sizes) {
        void* mem = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (mem == MAP_FAILED)
            throw std::runtime_error(std::format("mmap {} bytes: {}", size, std::strerror(errno)));
        chunks_.emplace_back(mem, size);
        // Unwired, idle arena memory gets compressed under pressure; the GPU only wires it while it runs.
        if (const int err = lock_chunked(mem, size))
            throw std::runtime_error(std::format("locking {:.1f} GB of expert arena failed ({}); try a smaller "
                                                 "--arena-gb",
                                                 size / 1e9, std::strerror(err)));
        mtl::Ref<MTL::Buffer> b(dev->newBuffer(mem, size, MTL::ResourceStorageModeShared, nullptr));
        if (!b)
            throw std::runtime_error("wrapping the expert arena in a Metal buffer failed");
        bufs_.push_back(std::move(b));
        bytes_ += size;
    }
    for (size_t l = 0; l < layers_.size(); ++l)
        for (int p = 0; p < 3; ++p)
            if (regions_[l][p].stride) {
                regions_[l][p].buf = bufs_[place[l][p].first].get();
                regions_[l][p].off = place[l][p].second;
            }
    for (uint32_t l = 0; l < layers_.size(); ++l)
        if (tails_[l].bytes && !map_tail(l))
            throw std::runtime_error("locking the lendable expert slots failed");
    bytes_ += tail_bytes_;

    table_buf_ = mtl::Ref<MTL::Buffer>(
        dev->newBuffer(std::max<uint64_t>(layers_.size() * n_expert_ * 4, 16), MTL::ResourceStorageModeShared));

    std::fill_n(static_cast<int32_t*>(table_buf_->contents()), layers_.size() * n_expert_, -1);
    slot_expert_.resize(nl);
    last_use_.resize(nl);
    pinned_.resize(nl);
    for (size_t l = 0; l < nl; ++l) {
        slot_expert_[l].assign(slots_[l], -1);
        last_use_[l].assign(slots_[l], 0);
        pinned_[l].assign(slots_[l], 0);
    }
    loading_.resize(nl);
    prefetched_slot_.resize(nl);
    for (size_t l = 0; l < nl; ++l) {
        loading_[l].assign(slots_[l], 0);
        prefetched_slot_[l].assign(slots_[l], 0);
    }
}

ExpertArena::~ExpertArena()
{
    if (trace_)
        std::fclose(trace_);
    if (pf_thread_.joinable()) {
        pf_thread_.request_stop();
        pf_cv_.notify_all();
        pf_thread_.join();
    }
    bufs_.clear();
    for (Tail& t : tails_) {
        t.buf = {};
        if (t.mem) {
            ::munlock(t.mem, t.bytes);
            ::munmap(t.mem, t.bytes);
        }
    }
    for (auto [mem, size] : chunks_) {
        ::munlock(mem, size);
        ::munmap(mem, size);
    }
}

void ExpertArena::read_into(uint32_t layer, std::span<const std::pair<int, int32_t>> loads, bool bulk)
{
    const auto t0 = Clock::now();
    const LayerParts& L = layers_[layer];
    struct Chunk {
        uint32_t load;
        int part;
        uint64_t off, bytes;
    };
    std::vector<Chunk> chunks;
    for (uint32_t i = 0; i < loads.size(); ++i)
        for (int p = 0; p < 3; ++p)
            for (uint64_t off = 0; off < L[p].bytes; off += kReadChunk)
                chunks.push_back({i, p, off, std::min(kReadChunk, L[p].bytes - off)});
    std::atomic<uint64_t> cached{0};
    readers_->run(chunks.size(), [&](size_t i) {
        const Chunk& c = chunks[i];
        const auto [e, s] = loads[c.load];
        const Part& p = L[c.part];
        const Region& r = regions_[layer][c.part];
        const auto [buf, off] = r.at(uint32_t(s));
        const auto c0 = Clock::now();
        gguf::read_exact(bulk ? p.bulk_fd : p.fd, static_cast<char*>(buf->contents()) + off + c.off, c.bytes,
                         p.file_off + uint64_t(e) * p.bytes + c.off);
        if (std::chrono::duration<double, std::micro>(Clock::now() - c0).count() < 120)
            cached.fetch_add(c.bytes, std::memory_order_relaxed);
    });
    stats_.cached_bytes += cached.load();
    stats_.read_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    for (const Part& p : L)
        stats_.read_bytes += loads.size() * p.bytes;
}

void ExpertArena::touch(uint32_t layer, std::span<const int> experts)
{
    trace('T', layer, experts, 0);
    static const double decay = std::exp2(-1.0 / 256);
    for (double& c : score_[layer])
        c *= decay;
    for (int e : experts)
        score_[layer][e] += 1.0;
}

void ExpertArena::note_prefill(uint32_t layer, std::span<const uint32_t> users)
{
    for (size_t e = 0; e < users.size() && e < usage_[layer].size(); ++e)
        usage_[layer][e] += users[e];
}

void ExpertArena::unpin(uint32_t layer) { std::ranges::fill(pinned_[layer], 0); }

void ExpertArena::unpin(uint32_t layer, std::span<const int32_t> slots)
{
    for (int32_t s : slots)
        pinned_[layer][s] = 0;
}

void ExpertArena::prefill()
{
    const auto t0 = Clock::now();
    auto* table = static_cast<int32_t*>(table_buf_->contents());
    std::vector<std::pair<int, int32_t>> loads;
    for (uint32_t l = 0; l < layers_.size(); ++l) {
        if (!layers_[l][0].bytes)
            continue;
        loads.clear();
        for (uint32_t s = 0; s < slots_[l]; ++s) {
            const int e = order_[l][s];
            loads.emplace_back(e, int32_t(s));
            slot_expert_[l][s] = e;
            table[l * n_expert_ + e] = int32_t(s);
        }
        read_into(l, loads, true);
    }
    stats_.prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    stats_.read_ms = 0;
    stats_.read_bytes = 0;
}

bool ExpertArena::ensure(uint32_t layer, std::span<const int> experts, int32_t* slots_out, bool pin, bool count_usage)
{
    auto* table = static_cast<int32_t*>(table_buf_->contents()) + uint64_t(layer) * n_expert_;
    auto& owner = slot_expert_[layer];
    auto& last = last_use_[layer];
    const uint32_t n_slots = slots_[layer];
    std::vector<char> taken(pinned_[layer]);
    if (pf_thread_.joinable()) {
        std::unique_lock lock(pf_m_);
        // A selected expert still being read ahead: wait for it; then every completed read ahead becomes resident
        // (before the event that lets the GPU route the layers after this one).
        for (int e : experts)
            for (uint32_t s = 0; s < n_slots; ++s)
                if (owner[s] == e && loading_[layer][s] == 1) {
                    const auto t0 = Clock::now();
                    pf_cv_.wait(lock, [&] { return loading_[layer][s] != 1; });
                    stats_.prefetch_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                }
        publish_prefetched();
        // Too few slots besides those still read ahead: wait for those reads (their experts become resident).
        const uint32_t usable = tails_[layer].bytes && !tails_[layer].mem ? regions_[layer][0].split : n_slots;
        size_t need = 0, open = 0;
        bool reading = false;
        for (int e : experts)
            need += table[e] < 0;
        for (uint32_t s = 0; s < usable; ++s) {
            reading |= loading_[layer][s] != 0;
            open += !taken[s] && !loading_[layer][s] && (owner[s] < 0 || table[owner[s]] != int32_t(s) ||
                                                         std::ranges::find(experts, owner[s]) == experts.end());
        }
        if (reading && open < need) {
            const auto t0 = Clock::now();
            pf_cv_.wait(lock, [&] { return std::ranges::none_of(loading_[layer], [](char c) { return c == 1; }); });
            stats_.prefetch_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            publish_prefetched();
        }
        for (uint32_t s = 0; s < n_slots; ++s) {
            if (loading_[layer][s])
                taken[s] = 1;
        }
        for (int e : experts)
            if (table[e] >= 0 && prefetched_slot_[layer][table[e]]) {
                prefetched_slot_[layer][table[e]] = 0;
                ++stats_.prefetch_used;
                pf_recent_used_ += 1.0;
            }
    }
    if (tails_[layer].bytes && !tails_[layer].mem)
        std::fill(taken.begin() + regions_[layer][0].split, taken.end(), 1);
    size_t misses = 0;
    for (int e : experts) {
        if (table[e] >= 0)
            taken[table[e]] = 1;
        else
            ++misses;
    }
    if (size_t(std::ranges::count(taken, 0)) < misses)
        return false;
    trace('E', layer, experts, uint32_t(misses));
    ++clock_;
    // Each use adds 1; scores halve every 256 calls, so usage long past counts for little. (Measured on GLM-5.3:
    // leaving prefill out of the scores, or one update per prefill group, raised steady decode misses ~20%.)
    static const double decay = std::exp2(-1.0 / 256);
    for (double& c : score_[layer])
        c *= decay;
    for (int e : experts) {
        if (count_usage)
            ++usage_[layer][e];
        score_[layer][e] += 1.0;
    }
    std::vector<size_t> missed;
    for (size_t i = 0; i < experts.size(); ++i) {
        const int32_t s = table[experts[i]];
        if (s >= 0) {
            slots_out[i] = s;
            last[s] = clock_;
            ++stats_.hits;
        } else {
            missed.push_back(i);
        }
    }
    if (pin)
        for (size_t i = 0; i < experts.size(); ++i)
            if (table[experts[i]] >= 0)
                pinned_[layer][table[experts[i]]] = 1;
    if (missed.empty())
        return true;
    std::vector<std::pair<int, int32_t>> loads;
    for (size_t i : missed) {
        int32_t victim = -1;
        for (uint32_t s = 0; s < n_slots; ++s) {
            if (taken[s])
                continue;
            if (owner[s] < 0) {
                victim = int32_t(s);
                break;
            }
            if (victim < 0)
                victim = int32_t(s);
            const double us = score_[layer][owner[s]], uv = score_[layer][owner[victim]];
            if (us < uv || (us == uv && last[s] < last[victim]))
                victim = int32_t(s);
        }
        if (owner[victim] >= 0) {
            table[owner[victim]] = -1;
            evicted_at_[layer][owner[victim]] = ++evictions_;
        }
        if (const uint64_t at = evicted_at_[layer][experts[i]]; at == 0)
            ++stats_.never_resident;
        else {
            const uint64_t ago = evictions_ - at;
            ++stats_.remiss[ago < 512 ? 0 : ago < 1024 ? 1 : ago < 2048 ? 2 : ago < 4096 ? 3 : 4];
        }
        owner[victim] = experts[i];
        table[experts[i]] = victim;
        prefetched_slot_[layer][victim] = 0;
        taken[victim] = 1;
        last[victim] = clock_;
        slots_out[i] = victim;
        if (pin)
            pinned_[layer][victim] = 1;
        loads.emplace_back(experts[i], victim);
        ++stats_.misses;
    }
    try {
        read_into(layer, loads);
    } catch (...) { // the slots hold parts of the experts: empty again
        for (const auto& [e, s] : loads) {
            table[e] = -1;
            owner[s] = -1;
            pinned_[layer][s] = 0;
        }
        throw;
    }
    return true;
}

void ExpertArena::prefetch(uint32_t layer, std::span<const int> experts)
{
    if (!pf_thread_.joinable()) {
        pf_readers_ = std::make_unique<gguf::ReadPool>(kReaders);
        pf_thread_ = std::jthread([this](std::stop_token st) { prefetch_loop(st); });
    }
    auto* table = static_cast<int32_t*>(table_buf_->contents()) + uint64_t(layer) * n_expert_;
    auto& owner = slot_expert_[layer];
    auto& last = last_use_[layer];
    const uint32_t n_slots = slots_[layer];
    std::lock_guard lock(pf_m_);
    std::vector<char> taken(pinned_[layer]);
    trace('P', layer, experts, 0);
    if (tails_[layer].bytes && !tails_[layer].mem)
        std::fill(taken.begin() + regions_[layer][0].split, taken.end(), 1);
    for (uint32_t s = 0; s < n_slots; ++s)
        if (loading_[layer][s])
            taken[s] = 1;
    for (int e : experts) {
        if (e < 0 || uint32_t(e) >= n_expert_ || table[e] >= 0 || std::ranges::find(owner, e) != owner.end())
            continue;
        int32_t victim = -1;
        for (uint32_t s = 0; s < n_slots; ++s) {
            if (taken[s])
                continue;
            if (owner[s] < 0) {
                victim = int32_t(s);
                break;
            }
            if (victim < 0)
                victim = int32_t(s);
            const double us = score_[layer][owner[s]], uv = score_[layer][owner[victim]];
            if (us < uv || (us == uv && last[s] < last[victim]))
                victim = int32_t(s);
        }
        if (victim < 0)
            return;
        if (owner[victim] >= 0) {
            table[owner[victim]] = -1;
            evicted_at_[layer][owner[victim]] = ++evictions_;
        }
        owner[victim] = e;
        last[victim] = clock_;
        taken[victim] = 1;
        loading_[layer][victim] = 1;
        prefetched_slot_[layer][victim] = 1;
        pf_recent_ = pf_recent_ * 0.998 + 1.0;
        pf_recent_used_ *= 0.998;
        pf_jobs_.push_back({layer, e, victim});
        ++pf_active_;
        ++stats_.prefetched;
    }
    pf_cv_.notify_all();
}

void ExpertArena::prefetch_loop(std::stop_token st)
{
    for (;;) {
        PrefetchJob job;
        {
            std::unique_lock lock(pf_m_);
            pf_cv_.wait(lock, st, [&] { return !pf_jobs_.empty(); });
            if (st.stop_requested())
                return;
            job = pf_jobs_.front();
            pf_jobs_.pop_front();
        }
        const LayerParts& L = layers_[job.layer];
        struct Chunk {
            int part;
            uint64_t off, bytes;
        };
        std::vector<Chunk> chunks;
        for (int p = 0; p < 3; ++p)
            for (uint64_t off = 0; off < L[p].bytes; off += kReadChunk)
                chunks.push_back({p, off, std::min(kReadChunk, L[p].bytes - off)});
        bool read = true;
        try {
            pf_readers_->run(chunks.size(), [&](size_t i) {
                const Chunk& c = chunks[i];
                const Part& p = L[c.part];
                const auto [buf, off] = regions_[job.layer][c.part].at(uint32_t(job.slot));
                gguf::read_exact(p.fd, static_cast<char*>(buf->contents()) + off + c.off, c.bytes,
                                 p.file_off + uint64_t(job.expert) * p.bytes + c.off);
            });
        } catch (const std::exception& e) {
            // A read ahead is only a guess: the slot goes back to empty, and a step that needs the expert reads it
            // (and reports the error).
            log::warn("reading expert {} of layer {} ahead: {}", job.expert, job.layer, e.what());
            read = false;
        }
        {
            std::lock_guard lock(pf_m_);
            if (read) {
                loading_[job.layer][job.slot] = 2;
                pf_done_.push_back(job);
            } else {
                loading_[job.layer][job.slot] = 0;
                slot_expert_[job.layer][job.slot] = -1;
            }
            --pf_active_;
        }
        pf_cv_.notify_all();
    }
}

bool ExpertArena::prefetch_worthwhile()
{
    ++pf_calls_;
    std::lock_guard lock(pf_m_);
    return pf_recent_ < 100 || pf_recent_used_ >= 0.35 * pf_recent_ || pf_calls_ % 16 == 0;
}

void ExpertArena::prefetch_wait()
{
    if (!pf_thread_.joinable())
        return;
    std::unique_lock lock(pf_m_);
    pf_cv_.wait(lock, [&] { return pf_active_ == 0; });
    publish_prefetched();
}

void ExpertArena::publish_prefetched()
{
    auto* table = static_cast<int32_t*>(table_buf_->contents());
    for (const PrefetchJob& job : pf_done_) {
        table[uint64_t(job.layer) * n_expert_ + job.expert] = job.slot;
        loading_[job.layer][job.slot] = 0;
    }
    pf_done_.clear();
}

std::vector<MTL::Buffer*> ExpertArena::tail_buffers() const
{
    std::vector<MTL::Buffer*> v;
    for (const Tail& t : tails_)
        if (t.buf)
            v.push_back(t.buf.get());
    return v;
}

bool ExpertArena::all_resident(uint32_t layer) const
{
    if (slots_[layer] < n_expert_)
        return false;
    const auto* table = static_cast<const int32_t*>(table_buf_->contents()) + uint64_t(layer) * n_expert_;
    return std::all_of(table, table + n_expert_, [](int32_t s) { return s >= 0; });
}

void ExpertArena::note_resident(uint32_t layer, std::span<const uint32_t> counts, uint32_t calls)
{
    const double decay = std::exp2(-double(calls) / 256);
    for (size_t e = 0; e < counts.size() && e < usage_[layer].size(); ++e) {
        score_[layer][e] = score_[layer][e] * decay + counts[e];
        usage_[layer][e] += counts[e];
        stats_.hits += counts[e];
    }
    clock_ += calls;
}

bool ExpertArena::lent() const
{
    return std::ranges::any_of(tails_, [](const Tail& t) { return t.bytes && !t.mem; });
}

void ExpertArena::lend(uint64_t bytes)
{
    prefetch_wait();
    uint64_t lent = 0;
    for (const Tail& t : tails_)
        if (t.bytes && !t.mem)
            lent += t.bytes;
    auto* table = static_cast<int32_t*>(table_buf_->contents());
    for (uint32_t l = uint32_t(layers_.size()); l-- > 0 && lent < bytes;) {
        Tail& t = tails_[l];
        if (!t.mem)
            continue;
        for (uint32_t s = regions_[l][0].split; s < slots_[l]; ++s) {
            if (pinned_[l][s])
                throw std::runtime_error("lending a pinned expert slot");
            if (const int e = slot_expert_[l][s]; e >= 0) {
                table[l * n_expert_ + e] = -1;
                slot_expert_[l][s] = -1;
            }
        }
        for (Region& r : regions_[l])
            r.tail = nullptr;
        // The buffer goes first: Metal keeps the pages it wraps until then (the system gets them back shortly after).
        t.buf = {};
        ::munlock(t.mem, t.bytes);
        ::munmap(t.mem, t.bytes);
        t.mem = nullptr;
        lent += t.bytes;
    }
}

bool ExpertArena::map_tail(uint32_t layer)
{
    Tail& t = tails_[layer];
    void* mem = ::mmap(nullptr, t.bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    const int err = mem == MAP_FAILED ? errno : lock_chunked(mem, t.bytes);
    if (err) {
        if (mem != MAP_FAILED)
            ::munmap(mem, t.bytes);
        return false;
    }
    t.mem = mem;
    t.buf = mtl::Ref<MTL::Buffer>(dev_->newBuffer(mem, t.bytes, MTL::ResourceStorageModeShared, nullptr));
    if (!t.buf)
        throw std::runtime_error("wrapping the lendable expert slots in a Metal buffer failed");
    for (Region& r : regions_[layer])
        if (r.stride)
            r.tail = t.buf.get();
    return true;
}

bool ExpertArena::reclaim()
{
    prefetch_wait();
    if (!lent())
        return true;
    bool all = true;
    for (uint32_t l = 0; l < layers_.size(); ++l)
        if (tails_[l].bytes && !tails_[l].mem && !map_tail(l)) {
            // They can stay lent (unused) and come back later.
            log::warn("taking back {:.1f} GB of lent expert slots failed; running without them", tails_[l].bytes / 1e9);
            all = false;
            break;
        }
    // Free slots take the best-scoring experts not resident (the prefill may have loaded some lend() evicted
    // elsewhere, displacing others).
    auto* table = static_cast<int32_t*>(table_buf_->contents());
    std::vector<std::pair<int, int32_t>> loads;
    std::vector<int> missing;
    for (uint32_t l = 0; l < layers_.size(); ++l) {
        if (!layers_[l][0].bytes)
            continue;
        const uint32_t usable = tails_[l].bytes && !tails_[l].mem ? regions_[l][0].split : slots_[l];
        missing.clear();
        for (int e = 0; e < int(n_expert_); ++e)
            if (table[l * n_expert_ + e] < 0)
                missing.push_back(e);
        std::ranges::stable_sort(missing, [&](int x, int y) { return score_[l][x] > score_[l][y]; });
        loads.clear();
        size_t next = 0;
        for (uint32_t s = 0; s < usable && next < missing.size(); ++s) {
            if (slot_expert_[l][s] >= 0)
                continue;
            const int e = missing[next++];
            slot_expert_[l][s] = e;
            table[l * n_expert_ + e] = int32_t(s);
            loads.emplace_back(e, int32_t(s));
        }
        if (loads.empty())
            continue;
        try {
            read_into(l, loads, true);
        } catch (const std::exception& ex) { // the slots hold parts of the experts: empty again, filled on demand
            for (const auto& [e, s] : loads) {
                table[l * n_expert_ + e] = -1;
                slot_expert_[l][s] = -1;
            }
            log::warn("refilling the taken-back expert slots: {}", ex.what());
            return false;
        }
    }
    return all;
}

// The trace: "MAKOTRC1", n_layer, n_expert, n_used (u32); per layer its slot count (u32), the expert in each slot
// (i32, -1 free) and the n_expert eviction scores (f32) as they stand at the first record; then records of a kind
// byte ('E' ensure, 'T' touch, 'P' prefetch), layer, count and misses (u16) and the experts (u16).
void ExpertArena::trace(char kind, uint32_t layer, std::span<const int> experts, uint32_t misses)
{
    if (!trace_)
        return;
    static std::mutex m;
    std::lock_guard lock(m);
    auto put = [&](const void* p, size_t n) { std::fwrite(p, 1, n, trace_); };
    if (!trace_started_) {
        trace_started_ = true;
        put("MAKOTRC1", 8);
        const uint32_t hdr[3] = {uint32_t(layers_.size()), n_expert_, n_used_};
        put(hdr, sizeof(hdr));
        for (size_t l = 0; l < layers_.size(); ++l) {
            const uint32_t ns = uint32_t(slot_expert_[l].size());
            put(&ns, 4);
            put(slot_expert_[l].data(), size_t(ns) * 4);
            const std::vector<float> s(score_[l].begin(), score_[l].end());
            put(s.data(), s.size() * 4);
        }
    }
    const uint16_t h[3] = {uint16_t(layer), uint16_t(experts.size()), uint16_t(misses)};
    put(&kind, 1);
    put(h, sizeof(h));
    for (int e : experts) {
        const uint16_t v = uint16_t(e);
        put(&v, 2);
    }
}

} // namespace mako::core
