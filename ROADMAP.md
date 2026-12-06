# Engineering roadmap

> Experimental plan — 2026-12-06. Checked items are observed results, not new implementation claims.

## M0 — Establish a baseline

- [x] Install Pascal-compatible PyTorch CUDA 12.6.
- [x] Validate a basic PyTorch matrix multiplication and Triton addition kernel.
- [x] Load the 35B MoE checkpoint and generate 16 raw tokens at 0.6 tok/s.
- [ ] Record exact upstream Git SHA, model revision, dependency lock, driver and system configuration.
- [ ] Isolate allocator configuration versus prompt length with a controlled 2×2 test.
- [ ] Compare desktop and headless runs over SSH; restore display manager after testing.
- [ ] Profile stock, balanced, sweetspot, turbo and fast on identical prompts and seeds.

**Gate:** reproducible results with peak allocated/reserved GPU memory, system RSS, disk reads, time to first token, generation throughput, errors and output samples. Record failed trials as well as successes.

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

## M3 — Long context

- [ ] Audit actual Qwen4 cache shapes and attention/index layout against the pinned checkpoint.
- [ ] Implement host KV/index storage with bounded GPU staging or tiled attention as appropriate.
- [ ] Evaluate Q8/Q4 cache compression separately from expert quantization; preserve reference semantics and measure quality.
- [ ] Reuse existing Inkling approaches only where compatible with Qwen4.
- [ ] Validate 2K, 4K, 8K, 16K, 32K, 64K and 128K total context (prompt plus output).
- [ ] Test retrieval at multiple positions, prompt ingestion, generation, memory, PCIe traffic and NVMe activity.

**Gate:** 131,072 total tokens on the target machine without OOM or silent truncation, with meaningful retrieval accuracy and documented speed. Feasibility and usability are not established yet.

## M4 — Benchmark and upstream contribution

- [ ] Compare equivalent model variants with llama.cpp/GGUF where available; document quantization and backend differences.
- [ ] Add unit tests for chunked decoding, cache operations and allocator limits.
- [ ] Publish reproducible commands, benchmark data and known limitations.
- [ ] Submit focused upstream patches where appropriate; retain original licenses and attribution.

## Non-goals

No claim of universal Pascal support, H100-class throughput, or 128K support before empirical validation. No model weight redistribution in this repository.
