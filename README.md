# spec-kv-engine (`v1.1.0`)

**A custom C++20 + Triton INT8 Paged KV-Cache, CUDA-Graph Speculative Decoding, and Continuous Batching Inference Engine engineered for 16 GB NVIDIA Tesla T4 GPUs (Turing, SM 7.5).**

`spec-kv-engine` pairs an atomic C++20 physical block allocator (`_spec_kv_cpp`), SM 7.5-compatible Triton INT8 KV-cache and GQA PagedAttention kernels (zero BF16 or FlashAttention-2 dependencies), lossless rejection sampling with instant block rollback, `CUDAGraphDraftRunner` fixed-shape draft capture (`3.50×–4.66×` faster draft dispatch, **`1.62×` end-to-end speculative speedup**), and an iteration-level continuous batching scheduler—fitting a 4-bit NF4 `Qwen2.5-7B-Instruct` target and an FP16 `Qwen2.5-0.5B-Instruct` draft concurrently inside **~6.8 GB VRAM** on a 16 GB T4.

---

## Architecture

```mermaid
flowchart TD
    Q["Incoming Request Queue (Prompt IDs + EOS / max_new_tokens)"] --> CB["ContinuousBatchScheduler (Iteration-Level Admission & Preemption)"]
    CB -->|"Batched Decode (B x 1) or Prefill"| ADP["HFPagedModelAdapter (4-bit NF4 Target / FP16 Draft)"]
    CB -->|"K=5 Speculative Mode"| ENG["SpeculativeEngine (Dual-Model Orchestrator)"]
    ENG -->|"1. Draft K tokens (q_len=1 CUDA Graph Replay)"| CGR["CUDAGraphDraftRunner (Static Buffers + Graph Pool)"]
    CGR -->|"Graph-Safe Decode Body"| ADP
    ENG -->|"2. Parallel Verify (K+1 tokens)"| ADP
    ENG -->|"3. Residual Resampling"| RS["speculative_verify (Exact Lossless Rejection Sampler)"]
    CB <-->|"reserve / commit / free_sequence"| BM["C++20 PagedBlockManager (_spec_kv_cpp, LIFO + RefCounts)"]
    ENG <-->|"Atomic reserve_speculative / commit_and_rollback"| BM
    ADP -->|"Quantize FP16 -> INT8 + FP16 Scales"| KW["Triton kv_write_int8 (SM 7.5)"]
    ADP -->|"GQA Online FP32 Softmax"| PA["Triton paged_attention_int8 / paged_causal_attention_int8"]
    KW --> POOL["Pre-Allocated INT8 KV Pool (Target: 113.75 MB | Draft: 24.75 MB)"]
    PA --> POOL
```

### Core Components
| Component | Path | Responsibility |
| :--- | :--- | :--- |
| **C++20 Block Allocator** | [`csrc/block_manager.hpp`](csrc/block_manager.hpp), [`csrc/bindings.cpp`](csrc/bindings.cpp) | LIFO free-block stack, refcounts, `reserve_speculative` (atomic OOM safety), `commit_and_rollback`, `verify_invariants` (`-std=c++20 -O3`, `pybind11`). |
| **INT8 KV-Cache Pool** | [`spec_kv/kv_cache.py`](spec_kv/kv_cache.py) | Pre-allocated per-layer `[L, B_pool, H_kv, block_size, D]` `int8` KV tensors + `[L, B_pool, H_kv, block_size]` `fp16` scales + padded `block_tables` builder. |
| **SM 7.5 Triton Kernels** | [`spec_kv/kernels/kv_write_int8.py`](spec_kv/kernels/kv_write_int8.py), [`spec_kv/kernels/paged_attn_int8.py`](spec_kv/kernels/paged_attn_int8.py) | Symmetric per-token per-head INT8 absmax quantization + scatter; GQA-aware single-token decode and multi-token causal verification kernels accumulating online softmax and $PV$ in `fp32`. |
| **Speculative Engine & Sampler** | [`spec_kv/speculative/rejection_sampler.py`](spec_kv/speculative/rejection_sampler.py), [`spec_kv/speculative/engine.py`](spec_kv/speculative/engine.py) | Exact lossless rejection sampling + residual resampling, dual-cache coordination, vocabulary slicing (`min(V_target, V_draft)`), and atomic block rollback after every round. |
| **HF Model Adapter** | [`spec_kv/models/hf_paged_adapter.py`](spec_kv/models/hf_paged_adapter.py) | Hooks HuggingFace Causal LMs (`attn_implementation="eager"`, `float16`, optional `BitsAndBytesConfig` 4-bit NF4) plus graph-safe [`forward_decode_graph_body`](spec_kv/models/hf_paged_adapter.py#L442-L492) without touching GPTQ/AWQ/NF4 linear kernels. |
| **CUDA Graph Draft Runner** | [`spec_kv/models/cuda_graph_runner.py`](spec_kv/models/cuda_graph_runner.py) | Captures fixed-shape `q_len == 1` draft decode graphs with static GPU buffers and shared `graph_pool_handle()`, bypassing host Python dispatch across `K` draft steps with `+0.01 MB` VRAM overhead. |
| **Continuous Batcher** | [`spec_kv/scheduler/continuous_batcher.py`](spec_kv/scheduler/continuous_batcher.py) | Iteration-level admission, ragged batched decode, immediate EOS/completion KV release, LIFO/newest preemption on VRAM pressure, and TTFT/TPOT/E2E telemetry. |

---

## Verified Empirical Results (Tesla T4, 16 GB VRAM)

> All **`40/40` `pytest` tests** passed on the Colab Tesla T4 suite (covering C++20 100k-step fuzzer, CUDA Triton INT8 kernel accuracy, 20k-trial Monte Carlo rejection-sampling distribution proofs, 500+ round rollback parity, continuous batching preemption, and the 6 CUDA Graph capture/replay/rollback tests in [`tests/test_cuda_graph_runner.py`](tests/test_cuda_graph_runner.py)).

### 1. Phase 5: Closing the CPU Launch Bottleneck (CUDA Graph Capture)
Target: `Qwen/Qwen2.5-7B-Instruct` (BitsAndBytes 4-bit NF4, `compute_dtype=float16`) + Draft: `Qwen/Qwen2.5-0.5B-Instruct` (FP16)

![Phase 5 CUDA Graph Speedup on Tesla T4](assets/cudagraph_speedup_t4.png)

#### Bench 5A — Draft Kernel Launch Latency (`T_dft(1)`, `ctx=256`, 50 repeats, Peak VRAM: `1,008.63 MB`)
| Batch Size | Eager `T_dft(1)` (ms) | CUDA Graph `T_dft(1)` (ms) | Launch Speedup |
| :---: | :---: | :---: | :---: |
| **1** | `28.055` | **`8.017`** | **`3.50×`** |
| **2** | `27.836` | **`7.863`** | **`3.54×`** |
| **4** | `37.196` | **`7.990`** | **`4.66×`** |
| **8** | `28.290` | **`8.502`** | **`3.33×`** |
| **16** | `28.297` | **`9.368`** | **`3.02×`** |

#### Bench 5B — End-to-End Speculative Decoding (`K=5`, `max_new_tokens=128`)
| Regime | Mode | Throughput (tok/s) | TPOT (ms) | Acceptance Rate ($\alpha$) | Speedup vs. `K=0` | Peak VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Code** | Baseline (`K=0`) | `15.82` | `63.21` | `n/a` | `1.00×` | `6,839.06` |
| **Code** | Eager Draft (`K=5`) | `14.73` | `67.89` | `0.653` | `0.93×` | `6,839.06` |
| **Code** | **CUDA Graph Draft (`K=5`)** | **`25.67`** | **`38.96`** | `0.653` | **`1.62×`** | `6,839.07` (`+0.01`) |
| **High-Entropy** | Baseline (`K=0`) | `16.46` | `60.75` | `n/a` | `1.00×` | `6,839.06` |
| **High-Entropy** | Eager Draft (`K=5`) | `8.17` | `122.40` | `0.215` | `0.50×` | `6,839.06` |
| **High-Entropy** | **CUDA Graph Draft (`K=5`)** | `14.59` | `68.54` | `0.215` | `0.89×` | `6,839.07` (`+0.01`) |

### 2. Continuous Batching vs. Static Batching (16 Heterogeneous Requests)
Model: `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) | INT8 KV Pool: `384 blocks × 16 slots`

![Continuous vs Static Batching on Tesla T4](assets/continuous_vs_static_t4.png)

| Scheduler | Throughput (tok/s) | p50 TTFT (ms) | p95 TTFT (ms) | Wasted Decode Slots | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Static Batching** | `34.05` | `11,664.8` | `19,498.4` | `1,408` | `5,786.83` |
| **Continuous Batching** | **`57.70` (`1.69×`)** | **`2,121.3` (`5.50×` lower)** | **`8,172.9` (`2.39×` lower)** | **`0`** | `5,786.83` |

### 3. Eager Speculative Regimes & Custom INT8 Hook vs. HuggingFace `DynamicCache`
Dual-Model Peak VRAM: `6,689–6,708 MB` (`113.75 MB` target + `24.75 MB` draft INT8 KV pools)

![Speculative Regimes on Tesla T4](assets/speculative_regimes_t4.png)

| Workload Regime (Eager) | Target `K=0` (tok/s) | Speculative `K=5` (tok/s) | Acceptance Rate ($\alpha$) | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **Greedy Chat-Templated Code** | `15.13` | **`18.57`** | `0.785` | **`1.23×`** |
| **Sampled Code (Bench 2A)** | `16.43` | `14.78` | `0.653` | `0.90×` |
| **High-Entropy Failure Mode** | `18.08` | `7.74` | `0.215` | `0.43×` |

- **Eager Decode Kernel Comparison (`Qwen2.5-7B-Instruct` NF4, T4):** Custom Triton INT8 PagedAttention Hook (`30.81 ms/step`) vs. Raw HuggingFace `DynamicCache` (`47.91 ms/step`) — **`1.56×` faster eager decode**.

### 4. Batch Scaling & Compute-Bound Crossover Sweep (`K=5`, `ctx=256`)

![Batch Scaling & Compute-Bound Crossover on Tesla T4](assets/batch_scaling_knee_t4.png)

| Batch Size | $T_{\text{tgt}}(1)$ (ms) | $T_{\text{tgt}}(K{+}1)$ (ms) | $T_{\text{dft}}(1)$ (ms) | Empirical Hi-$\alpha$ (`0.653`) | Empirical Lo-$\alpha$ (`0.215`) | Modeled CUDA-Graph Draft (`T_dft=5 ms`, $\alpha=0.653$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `52.18` | `84.75` | `29.81` | `0.59×` | `0.28×` | **`1.26×`** |
| **2** | `58.71` | `89.98` | `29.50` | `0.66×` | `0.31×` | **`1.36×`** |
| **4** | `83.83` | `99.87` | `43.11` | `0.71×` | `0.34×` | **`1.78×`** |
| **8** | `88.64` | `128.73` | `29.70` | `0.85×` | `0.41×` | **`1.53×`** |
| **16** | `95.60` | `224.77` | `30.07` | `0.68×` | `0.32×` | **`1.02×` (knee)** |

---

## Systems Bottleneck & Roofline Analysis

1. **Why the Custom Triton INT8 Hook Beats HuggingFace `DynamicCache` by `1.56×` (`30.81 ms` vs. `47.91 ms`):**
   HuggingFace's eager `DynamicCache` repeatedly calls `torch.cat` to grow per-layer FP16 KV tensors at every decode step, triggering dynamic HBM allocations and copying the entire prefix history every step. Our [`PagedKVCache`](spec_kv/kv_cache.py) pre-allocates contiguous INT8 slab pools once (`113.75 MB` for target) and scatters only the new token via [`kv_write_int8`](spec_kv/kernels/kv_write_int8.py) while reading INT8 weights/KV blocks at half the HBM byte volume on T4's `320 GB/s` memory bus.
2. **Eliminating the `~28–30 ms` CPU Launch Bottleneck via `CUDAGraphDraftRunner` (`0.93× -> 1.62×` Jump):**
   In eager mode, the 24-layer `0.5B` draft model was completely CPU launch-bound (`~28.06 ms` at `B=1` through `28.30 ms` at `B=16`), causing $K=5$ draft steps to burn `~140 ms/round` in Python/CUDA kernel dispatch and stalling Code generation (`alpha=0.653`) at `0.93×`. Capturing the fixed-shape `q_len == 1` decode body in [`CUDAGraphDraftRunner`](spec_kv/models/cuda_graph_runner.py) cuts `T_dft(1)` to `8.017 ms` (`3.50×` at `B=1`, `4.66×` at `B=4`), turning an eager slowdown (`14.73 tok/s`) into a **`1.62×` end-to-end speedup (`25.67 tok/s`, `38.96 ms TPOT`)** with only `+0.01 MB` VRAM overhead (`6,839.06 -> 6,839.07 MB`). Even on the low-acceptance failure mode (`alpha=0.215`), throughput improves from `0.50×` (`8.17 tok/s`) to `0.89×` (`14.59 tok/s`).
3. **Why `Batch=16` (`96` Verification Tokens) Hits the T4 SM 7.5 Compute-Bound Knee:**
   At $B=1..4$, `Qwen2.5-7B` 4-bit verification is memory-bandwidth bound on weight reads (`T_tgt(K+1)` grows modestly from `84.75 ms` to `99.87 ms` as tokens jump `6 -> 24`). At $B=16$ with $K=5$, the single target verification pass processes `16 × 6 = 96` tokens concurrently, crossing T4's SM 7.5 arithmetic intensity ridge point for NF4 dequantization + FP16 Tensor Core GEMMs (`T_tgt(K+1)` jumps to `224.77 ms` while single-token `T_tgt(1)` rises only slightly to `95.60 ms`), compressing speculative speedup back toward the `1.0×` break-even knee.

---

## Reproducibility & Verification

### Local Build & CPU / Mock Test Suite (Linux / WSL)
```bash
pip install -e . --no-build-isolation
python -m pytest tests/test_block_manager.py tests/test_rejection_sampler.py tests/test_speculative_rollback.py tests/test_continuous_batcher.py tests/test_cuda_graph_runner.py -v
```

### Full CUDA Test Suite & Regenerating Charts
```bash
# Run all 40 tests (including CUDA Triton kernel & CUDA Graph tests when a GPU is available)
python -m pytest -v

# Regenerate README charts under assets/
python scripts/generate_charts.py
```

### Colab / NVIDIA Tesla T4 Benchmarks
```bash
# Phase 1: INT8 kv_write + paged_attention_int8 microbenchmarks
python benchmarks/bench_phase1_t4.py

# Phase 2: Dual-model speculative decoding sweep (K in [3, 5, 7])
python benchmarks/bench_phase2_t4.py --target-model Qwen/Qwen2.5-7B-Instruct --draft-model Qwen/Qwen2.5-0.5B-Instruct

# Phase 3: Continuous vs. static batching & failure-mode crossover sweep
python benchmarks/bench_phase3_t4.py --target-model Qwen/Qwen2.5-7B-Instruct --draft-model Qwen/Qwen2.5-0.5B-Instruct

# Phase 5: CUDA Graph draft launch latency & end-to-end speculative speedup
python benchmarks/bench_phase5_cudagraph_t4.py --target-model Qwen/Qwen2.5-7B-Instruct --draft-model Qwen/Qwen2.5-0.5B-Instruct
```

---

## Next Engineering Milestones
- **CUDA Graph Capture for Fixed-Shape Draft Decode — Completed (`v1.1.0`):** Implemented [`CUDAGraphDraftRunner`](spec_kv/models/cuda_graph_runner.py) and graph-safe [`forward_decode_graph_body`](spec_kv/models/hf_paged_adapter.py#L442-L492), cutting `T_dft(1)` from `28.055 ms -> 8.017 ms` (`3.50×`) and lifting Code `K=5` speculative throughput from `0.93× -> 1.62×` (`25.67 tok/s`) on Tesla T4.
- **C++20 Scheduler & Tensor Packing Loop:** Move `ContinuousBatchScheduler.step()` slot-mapping and block-table tensor construction into `_spec_kv_cpp` to eliminate per-iteration host overhead at high concurrency.
- **Fused NF4 Dequant + Verification Attention Kernels:** Reduce 4-bit weight dequantization register traffic and fuse speculative logit verification to push the compute-bound batch knee past `B=16` on SM 7.5.
