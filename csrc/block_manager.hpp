#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace spec_kv {

struct SequenceKVState {
    int32_t committed_len = 0;
    int32_t speculative_len = 0;
    std::vector<int32_t> block_table;
};

class PagedBlockManager {
public:
    PagedBlockManager(int32_t total_blocks, int32_t block_size)
        : total_blocks_(total_blocks), block_size_(block_size) {
        if (total_blocks < 0) {
            throw std::invalid_argument("total_blocks must be non-negative");
        }
        if (block_size <= 0) {
            throw std::invalid_argument("block_size must be positive");
        }

        ref_counts_.assign(static_cast<size_t>(total_blocks), 0);
        free_blocks_.reserve(static_cast<size_t>(total_blocks));
        // Push in descending order so the initial LIFO pops return 0, 1, 2, ...
        for (int32_t block_id = total_blocks - 1; block_id >= 0; --block_id) {
            free_blocks_.push_back(block_id);
        }
    }

    [[nodiscard]] static constexpr int64_t ceil_div(int64_t a, int32_t b) noexcept {
        if (a <= 0) {
            return 0;
        }
        const int64_t denom = static_cast<int64_t>(b);
        return (a + denom - 1) / denom;
    }

    bool reserve_speculative(int64_t seq_id, int32_t num_draft_tokens) {
        if (num_draft_tokens < 0) {
            throw std::invalid_argument("num_draft_tokens must be non-negative");
        }

        const auto it = sequences_.find(seq_id);
        const int32_t committed_len = (it != sequences_.end()) ? it->second.committed_len : 0;
        const size_t current_blocks = (it != sequences_.end()) ? it->second.block_table.size() : 0;

        const int64_t new_spec_len_64 =
            static_cast<int64_t>(committed_len) + static_cast<int64_t>(num_draft_tokens);
        if (new_spec_len_64 > std::numeric_limits<int32_t>::max()) {
            throw std::overflow_error("speculative_len exceeds int32_t limit");
        }

        const int64_t needed_blocks_64 = ceil_div(new_spec_len_64, block_size_);
        if (needed_blocks_64 > static_cast<int64_t>(current_blocks)) {
            const int64_t additional_blocks_64 =
                needed_blocks_64 - static_cast<int64_t>(current_blocks);
            if (additional_blocks_64 > static_cast<int64_t>(free_blocks_.size())) {
                // Insufficient free blocks: return false without mutating any state.
                return false;
            }

            SequenceKVState& state = (it != sequences_.end()) ? it->second : sequences_[seq_id];
            state.block_table.reserve(static_cast<size_t>(needed_blocks_64));
            for (int64_t i = 0; i < additional_blocks_64; ++i) {
                state.block_table.push_back(allocate_block());
            }
            state.speculative_len = static_cast<int32_t>(new_spec_len_64);
            return true;
        }

        SequenceKVState& state = (it != sequences_.end()) ? it->second : sequences_[seq_id];
        const size_t target_blocks = static_cast<size_t>(needed_blocks_64);
        while (state.block_table.size() > target_blocks) {
            pop_and_release(state.block_table);
        }
        state.speculative_len = static_cast<int32_t>(new_spec_len_64);
        return true;
    }

    void commit_and_rollback(int64_t seq_id, int32_t num_accepted) {
        const auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) {
            throw std::out_of_range("Sequence ID not found: " + std::to_string(seq_id));
        }

        SequenceKVState& state = it->second;
        const int32_t max_accept = state.speculative_len - state.committed_len;
        if (num_accepted < 0 || num_accepted > max_accept) {
            throw std::invalid_argument(
                "num_accepted (" + std::to_string(num_accepted) +
                ") out of valid range [0, " + std::to_string(max_accept) + "]");
        }

        state.committed_len += num_accepted;
        state.speculative_len = state.committed_len;

        const size_t keep_blocks = static_cast<size_t>(ceil_div(state.committed_len, block_size_));
        while (state.block_table.size() > keep_blocks) {
            pop_and_release(state.block_table);
        }
    }

    void free_sequence(int64_t seq_id) {
        const auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) {
            return;
        }

        auto& block_table = it->second.block_table;
        while (!block_table.empty()) {
            pop_and_release(block_table);
        }
        sequences_.erase(it);
    }

    [[nodiscard]] std::vector<int32_t> get_block_table(int64_t seq_id) const {
        const auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) {
            throw std::out_of_range("Sequence ID not found: " + std::to_string(seq_id));
        }
        return it->second.block_table;
    }

    [[nodiscard]] int32_t get_committed_len(int64_t seq_id) const {
        const auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) {
            throw std::out_of_range("Sequence ID not found: " + std::to_string(seq_id));
        }
        return it->second.committed_len;
    }

    [[nodiscard]] int32_t get_speculative_len(int64_t seq_id) const {
        const auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) {
            throw std::out_of_range("Sequence ID not found: " + std::to_string(seq_id));
        }
        return it->second.speculative_len;
    }

    [[nodiscard]] bool has_sequence(int64_t seq_id) const noexcept {
        return sequences_.find(seq_id) != sequences_.end();
    }

    [[nodiscard]] int32_t num_free_blocks() const noexcept {
        return static_cast<int32_t>(free_blocks_.size());
    }

    [[nodiscard]] int32_t num_active_blocks() const noexcept {
        int32_t active = 0;
        for (const int32_t rc : ref_counts_) {
            if (rc > 0) {
                ++active;
            }
        }
        return active;
    }

    [[nodiscard]] int32_t total_blocks() const noexcept {
        return total_blocks_;
    }

    [[nodiscard]] int32_t block_size() const noexcept {
        return block_size_;
    }

    [[nodiscard]] size_t num_sequences() const noexcept {
        return sequences_.size();
    }

    [[nodiscard]] bool verify_invariants() const {
        const size_t total = static_cast<size_t>(total_blocks_);
        if (ref_counts_.size() != total) {
            return false;
        }

        std::vector<uint8_t> in_free(total, 0);
        for (const int32_t block_id : free_blocks_) {
            if (block_id < 0 || block_id >= total_blocks_) {
                return false;
            }
            const size_t idx = static_cast<size_t>(block_id);
            if (in_free[idx] != 0) {
                // Duplicate block ID in free_blocks_
                return false;
            }
            if (ref_counts_[idx] != 0) {
                return false;
            }
            in_free[idx] = 1;
        }

        std::vector<int32_t> computed_refs(total, 0);
        for (const auto& [seq_id, state] : sequences_) {
            (void)seq_id;
            if (state.committed_len < 0 || state.speculative_len < state.committed_len) {
                return false;
            }
            const int64_t expected_blocks = ceil_div(state.speculative_len, block_size_);
            if (state.block_table.size() != static_cast<size_t>(expected_blocks)) {
                return false;
            }
            for (const int32_t block_id : state.block_table) {
                if (block_id < 0 || block_id >= total_blocks_) {
                    return false;
                }
                ++computed_refs[static_cast<size_t>(block_id)];
            }
        }

        size_t active_blocks = 0;
        for (size_t idx = 0; idx < total; ++idx) {
            if (ref_counts_[idx] != computed_refs[idx]) {
                return false;
            }
            const bool is_active = ref_counts_[idx] > 0;
            const bool is_free = in_free[idx] != 0;
            if (is_active == is_free) {
                return false;
            }
            if (is_active) {
                ++active_blocks;
            }
        }

        return (active_blocks + free_blocks_.size()) == total;
    }

private:
    int32_t allocate_block() {
        const int32_t block_id = free_blocks_.back();
        free_blocks_.pop_back();
        ++ref_counts_[static_cast<size_t>(block_id)];
        return block_id;
    }

    void pop_and_release(std::vector<int32_t>& block_table) {
        const int32_t block_id = block_table.back();
        block_table.pop_back();
        const size_t idx = static_cast<size_t>(block_id);
        if (ref_counts_[idx] <= 0) {
            throw std::logic_error("Double release detected for block " + std::to_string(block_id));
        }
        --ref_counts_[idx];
        if (ref_counts_[idx] == 0) {
            free_blocks_.push_back(block_id);
        }
    }

    int32_t total_blocks_;
    int32_t block_size_;
    std::vector<int32_t> free_blocks_;
    std::vector<int32_t> ref_counts_;
    std::unordered_map<int64_t, SequenceKVState> sequences_;
};

}  // namespace spec_kv
