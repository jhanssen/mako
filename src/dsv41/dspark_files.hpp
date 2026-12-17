#pragma once

#include "gguf/gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace mako::dsv41 {

// One tensor of a DSpark drafter, in the file it is read from.
struct DrafterEntry {
    gguf::Type type;
    uint64_t off, bytes;
    std::vector<uint64_t> dims; // innermost first
    bool to_q8 = false;         // BF16 in the file, Q8_0 once loaded (bf16_to_q8_0)
};
// By dspark.json's names (mtp.<block>.*), each expert its own entry.
using DrafterTensors = std::map<std::string, DrafterEntry>;

// What the engine's drafter is built for; a GGUF's metadata must agree.
struct DrafterShape {
    uint32_t blocks, rows, experts, used, n_embd, window;
    int32_t noise;
    std::span<const uint32_t> targets;
};

// dspark.json, its offsets into dspark.bin.
DrafterTensors read_dspark_index(const std::filesystem::path& index);
// A drafter GGUF (architecture dflash): offsets into it, BF16 matrices marked to_q8, stacked experts split.
DrafterTensors read_dspark_gguf(const std::string& path, const DrafterShape& shape);
// Q8_0 of n BF16 values (n a multiple of 32): per 32 a half scale d = max|x| / 127 and int8 round(x / d).
void bf16_to_q8_0(const uint16_t* src, std::byte* dst, uint64_t n);

} // namespace mako::dsv41
