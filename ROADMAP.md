# Engineering roadmap — Fast prefill, long context

> Experimental plan — updated 2026-12-07. Checked items are observed results, not new implementation claims.

## Repositioning — December 2026

**Mission:** make Qwen4 35B-A3B a daily local coding/chat model, not merely fit a 35B MoE into 4 GB VRAM. Primary target: GTX 1650 Super 4 GB, Ryzen 5 1600 AF, 32 GB RAM, planned SSD. Secondary: GTX 1050 Mobile, 16 GB RAM, NVMe.

Historical operator-reported Qwen3.6 35B Q3 llama.cpp results on the laptop: 10–12 tok/s decode, 150–200 tok/s prefill, with `-ngl 99 --n-cpu-moe 40`; large host-resident contexts were possible at reduced speed. Qwen4 is the preferred newer model. Its N-gram/Engram-like memory, sparse attention, recurrent state and hyper-connections must be profiled separately before assigning blame.

External Magnitude 0.3.18 reference: 13 short decode trials, mean 9.81, median 10.30, max 10.39 tok/s; prefill 15.05 tok/s at 1,862 tokens, TTFT 123.80 s. Nominal 4K interrupted; long endurance and prefix reuse not established. GPU activity 97.72% prefill / 87.17% decode. Source revision b921e76d6ed7f79ba9307a96828dc8b9b0ddfa40. Raw campaign data remain local.

| Metric | Initial gate | Advanced | Stretch |
|---|---:|---:|---:|
| Uncached prefill | 30 tok/s | 75 tok/s | 150–200 tok/s |
| Short-context decode | Reproduce ~33 tok/s reference | 40 tok/s | 50 tok/s (MTP optional) |
| Total context | 8–32K | 64–128K | 256K (262,144 tokens) |

These are research goals, not predictions. Prefill is the primary optimization metric. Lower throughput at long context is explicitly acceptable. The eventual backend is not predetermined: compare LookAtMyQuant, Magnitude, llama.cpp and relevant forks under controlled conditions; review licenses before code reuse.

## December 7 — New target-machine baseline and decision gate

- [x] External llama.cpp b12974: 33.19 tok/s over 908 tokens, IQ1_M, 2K context, F16 KV, no MTP; prefill 17.07 tok/s on 28 tokens. Historical single-run reference, not a controlled regression threshold.
- [x] Review tagged ClassLRU source: grouped banks, eight frequency classes, 128-token score half-life, protected current selections, batched async uploads, router readback synchronization, optional CPU miss branch.
- [x] Compare native Qwen4 cold expert and prefill paths in fork main.
- [ ] Establish controlled reference and capture exact full SHA, model hash and request, reproduce >=3 times.
- [ ] Profile PLE residency, pinned host buffers, PCIe width, GPU-first misses and graph splits independently.
- [ ] Prioritize long uncached prefill and cache-aware batching; tune before rewriting.
- [ ] Trace/replay cache policies and validate against upstream tuner; measure missed bytes and stalls, not only hits.
- [ ] Evaluate independent PLE/expert quantization and quality, host-resident KV/index state at 128K/256K.
- [ ] Use llama.cpp as practical reference and near-term execution arm; retain native LAMQ as compact-format research arm. Decide integration/fork only after matched benchmarks; no wholesale rewrite now.

Details: [research note](research/2026-12-07-llamacpp-baseline.md) and [benchmark protocol](BENCHMARK_PROTOCOL.md).

## M0 — Establish a baseline

- [x] Install Pascal-compatible PyTorch CUDA 12.6.
- [x] Validate a basic PyTorch matrix multiplication and Triton addition kernel.
- [x] Load the 35B MoE checkpoint and generate 16 raw tokens at 0.6 tok/s.
- [ ] Record exact upstream Git SHA, model revision, dependency lock, driver and system configuration.
- [ ] Isolate allocator configuration versus prompt length with a controlled 2×2 test.
- [ ] Compare desktop and headless runs over SSH; restore display manager after testing.
- [ ] Profile stock, balanced, sweetspot, turbo and fast on identical prompts and seeds.

**Gate:** reproducible results with peak allocated/reserved GPU memory, system RSS, disk reads, time to first token, generation throughput, errors and output samples. Record failed trials as well as successes.

## M0b — Component profiling (priority)

- [ ] Benchmark HDD baseline then SSD on target PC; benchmark identical GGUF, prompts, context, thinking and cache conditions across supported engines.
- [ ] Pin versions and checkpoint; isolate cold runtime, warm expert cache, prefix reuse and thermal effects.
- [ ] Profile N-gram gathers, QSA/index selection, recurrent updates, hyper-connections, MoE routing, expert GEMM and output projection separately.
- [ ] Measure component time, bytes transferred, synchronization, tensor shapes and peak allocations.
- [ ] Validate cancellation, temperature guards and GPU idle after client timeout.
- [ ] Publish sanitized scripts and raw benchmark data.

**Gate:** ranked measured prefill bottlenecks, not assumptions about Engram.

## M1 — Fit normal chat into 4 GB

- [ ] Inspect the installed Qwen4 runtime around `_packed_matvec_or_matmul`, `lm_head`, `trellis_states`, and prefill.
- [ ] Instrument tensor shapes, dtype, device and peak allocations; confirm the failing path.
- [ ] Evaluate chunked prefill, preserving position offsets, recurrent state and KV semantics.
- [ ] Compute only final-token logits for ordinary prefill when semantics allow.
- [ ] Implement bounded row/block decoding or a fused packed output-head kernel if necessary.
- [ ] Add a CPU output-head fallback as an optional diagnostic path.

**Gate:** complete a normal templated chat prompt and generate at least 64 tokens without OOM; compare logits and deterministic outputs against an unmodified reference on sufficient-VRAM hardware. Measure latency regressions.

## M2 — Explicit memory budget

- [ ] Add a configurable GPU budget and report resident weights, fixed state, KV, expert caches and workspace separately.
- [ ] Investigate host expert staging and cache limits; do not assume all current caches reside on GPU.
- [ ] Prefer bounded buffers and graceful errors to allocation failure.
- [ ] Test GTX 1050 and GTX 1650 Super; record architecture-specific kernel behavior.

**Gate:** repeated short chat runs within the physical VRAM budget with no unbounded growth.

## M2b — Fast prefill and expert streaming (primary performance milestone)

- [ ] Group token rows by expert per layer while preserving routing and accumulation semantics.
- [ ] Sweep microbatch sizes and quantized GEMM versus per-token GEMV; amortize expert transfers.
- [ ] Evaluate hybrid CPU/GPU compute based on residency and batch size.
- [ ] Batch N-gram gathers, tile QSA, optimize recurrent updates and avoid unnecessary synchronization.
- [ ] Use separate placement strategies for prefill and decode if beneficial.
- [ ] Study Magnitude's aligned reads, host cache, route lookahead, staging and separate Vulkan transfer queue.
- [ ] Compare LRU, ClassLRU, LFU, trace-derived cost-aware admission and per-group allocation, reusable buffers and async copies; measure hits, misses, bytes and stalls.
- [ ] Avoid mandatory CPU expert compute for RAM-resident weights; GPU-first policy on target, adaptive CPU share only where measured beneficial.
- [ ] Separate PLE residency from expert caches; test pinned staging vs full pinned weights, preserve memory for context.
- [ ] Benchmark uncached 128–8192-token prompts and report TTFT. Pursue 30, 75, then 150–200 tok/s on target.

**Gate:** correct outputs, bounded memory and controlled end-to-end improvements. No claims of overlap based solely on GPU activity.

## M3 — Long context and prefix reuse

- [ ] Audit actual Qwen4 cache shapes and attention/index layout against the pinned checkpoint.
- [ ] Implement host KV/index storage with bounded GPU staging or tiled attention as appropriate.
- [ ] Evaluate Q8/Q4 cache compression separately from expert quantization; preserve reference semantics and measure quality.
- [ ] Reuse existing Inkling approaches only where compatible with Qwen4.
- [ ] Validate 2K, 4K, 8K, 16K, 32K, 64K, 128K (131,072) and 256K (262,144) total context (prompt plus output).
- [ ] Test retrieval at multiple positions, prompt ingestion, generation, memory, PCIe traffic and NVMe activity.

- [ ] Store long-context state primarily in RAM; audit bytes/token including sparse indices, recurrent and N-gram history, not just conventional KV.
- [ ] Allocate progressively and coordinate host budgets with expert caches; evaluate bounded optional SSD spill rather than uncontrolled swap.
- [ ] Validate exact-prefix reuse, append-only turns, divergence, session isolation and persistent checkpoints; preserve all required state.
- [ ] Test retrieval at early/middle/late positions, multi-hop retrieval, incremental append and generation near the limit.
- [ ] Report uncached ingestion, cached TTFT, decode at depth, memory and I/O separately.

**128K gate:** 131,072 total tokens on the target without OOM or silent truncation, with meaningful retrieval and documented speed.

**Final 256K gate:** same at 262,144 total tokens, including successful continuation and correct state restoration. Slower generation is acceptable. Report whether RAM alone suffices or SSD spill is needed. Neither capacity is yet validated.

## M4 — Benchmark and upstream contribution

- [ ] Compare equivalent model variants with llama.cpp/GGUF where available; document quantization and backend differences.
- [ ] Add unit tests for chunked decoding, cache operations and allocator limits.
- [ ] Publish reproducible commands, benchmark data and known limitations.
- [ ] Submit focused upstream patches where appropriate; retain original licenses and attribution.

## M5 — Daily driver

- [ ] Validate sustained decode and quality across quantizations.
- [ ] Explore MTP and DFlash2 only after stable non-speculative baseline and validated memory budget; measure acceptance, verification overhead and quality. 40–50 tok/s stretch, not demonstrated.
- [ ] Provide OpenAI-compatible streaming API, reliable cancellation, thinking controls, tool calling and prefix reuse.
- [ ] Validate real multi-turn OpenCode workflows; optional Genesis integration.
- [ ] Select final backend based on measurements and licensing; preserve attribution.

## Non-goals

No claim of universal Pascal support, H100-class throughput, or 128K/256K support before empirical validation. No model weight redistribution in this repository.
