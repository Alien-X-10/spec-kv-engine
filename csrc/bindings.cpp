#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "block_manager.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_spec_kv_cpp, m) {
    m.doc() = "C++20 PagedBlockManager for speculative decoding KV-cache management";

    py::class_<spec_kv::SequenceKVState>(m, "SequenceKVState")
        .def(py::init<>())
        .def_readonly("committed_len", &spec_kv::SequenceKVState::committed_len)
        .def_readonly("speculative_len", &spec_kv::SequenceKVState::speculative_len)
        .def_readonly("block_table", &spec_kv::SequenceKVState::block_table);

    py::class_<spec_kv::PagedBlockManager>(m, "PagedBlockManager")
        .def(
            py::init<int32_t, int32_t>(),
            py::arg("total_blocks"),
            py::arg("block_size"),
            "Initialize a PagedBlockManager with total_blocks and block_size.")
        .def(
            "reserve_speculative",
            &spec_kv::PagedBlockManager::reserve_speculative,
            py::arg("seq_id"),
            py::arg("num_draft_tokens"),
            "Reserve blocks for committed_len + num_draft_tokens tokens; returns False without mutation on OOM.")
        .def(
            "commit_and_rollback",
            &spec_kv::PagedBlockManager::commit_and_rollback,
            py::arg("seq_id"),
            py::arg("num_accepted"),
            "Commit num_accepted speculative tokens and release trailing unused blocks.")
        .def(
            "free_sequence",
            &spec_kv::PagedBlockManager::free_sequence,
            py::arg("seq_id"),
            "Release all blocks owned by seq_id.")
        .def(
            "get_block_table",
            &spec_kv::PagedBlockManager::get_block_table,
            py::arg("seq_id"),
            "Return the physical block ID table for seq_id.")
        .def(
            "get_committed_len",
            &spec_kv::PagedBlockManager::get_committed_len,
            py::arg("seq_id"),
            "Return the committed token count for seq_id.")
        .def(
            "get_speculative_len",
            &spec_kv::PagedBlockManager::get_speculative_len,
            py::arg("seq_id"),
            "Return the speculative token count (committed + reserved draft) for seq_id.")
        .def(
            "has_sequence",
            &spec_kv::PagedBlockManager::has_sequence,
            py::arg("seq_id"),
            "Return True if seq_id is currently tracked.")
        .def(
            "num_free_blocks",
            &spec_kv::PagedBlockManager::num_free_blocks,
            "Return number of blocks currently in the LIFO free stack.")
        .def(
            "num_active_blocks",
            &spec_kv::PagedBlockManager::num_active_blocks,
            "Return number of currently allocated blocks (ref_count > 0).")
        .def(
            "total_blocks",
            &spec_kv::PagedBlockManager::total_blocks,
            "Return total physical blocks managed.")
        .def(
            "block_size",
            &spec_kv::PagedBlockManager::block_size,
            "Return number of token slots per block.")
        .def(
            "num_sequences",
            &spec_kv::PagedBlockManager::num_sequences,
            "Return count of tracked sequences.")
        .def(
            "verify_invariants",
            &spec_kv::PagedBlockManager::verify_invariants,
            "Check active + free == total_blocks, zero duplicates in free_blocks_, and exact refcount parity.");
}
