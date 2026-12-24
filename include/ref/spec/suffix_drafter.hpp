// ref/spec/suffix_drafter.hpp - reference declaration for the SuffixDrafter type.
// The ported counterpart lives in include/baloon/suffix_drafter.hpp.
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

namespace baloon {
namespace suffix {

constexpr uint32_t WAYS = 4;

class SuffixDrafter {
public:
    explicit SuffixDrafter(uint64_t table_slots = 1u << 12, uint64_t min_match = 3, uint64_t max_match = 32);
    uint64_t min_match() const;
    uint64_t max_match() const;
    uint64_t size() const;
    const std::vector<uint32_t>& history() const;
    uint64_t capacity() const;
    void reset();
    uint64_t key_at(uint64_t i) const;
    void append(uint32_t tok);
    std::vector<uint32_t> propose(uint64_t max_k) const;
    uint64_t last_match_len() const;
};

}  // namespace suffix
}  // namespace baloon

