# 2026-12-07 — Qwen4 at 33.19 tok/s on 4 GB Turing

## Evidence and scope

Operator-reported local experiments, not independently rerun. GTX 1650 Super 4 GB (SM75), Ryzen 5 1600 AF, 32 GB RAM, Linux Mint, HDD. llama.cpp reported 72a780e / b12974, CUDA ARCHS=750, graphs enabled, GNU 13.3.0. The tag source was accessible for review; the short commit ref did not resolve remotely, so verify the full local SHA and tag identity before publishing a controlled comparison.

Model: [Bartowski Qwen4-35B-A3B-IQ1_M.gguf](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF), reported 20.29 GiB, mixed quantization 3.09 BPW, qwen4exp, 56.38B counted parameters including additional embeddings, 40 layers (+1 MTP), 256 experts, top-8, native context 1,048,576. The IQ1_M label is not a uniform bit width. PLE table 10,986 MiB; host experts 7,236 MiB.

| Run | Decode tok/s | Prefill tok/s | Prompt / output tokens | Configuration |
|---|---:|---:|---|---|
| A | 2.67 | 2.62 | 31 / 615 | mmap, lazy default, share .99, 16K, Q8 KV, batch 512 |
| B | 4.67 | 3.43 | 30 / 954 | mmap, lazy off, share .99, 2K, batch 128, cmoe |
| C | 14.17 | 7.73 | 28 / 885 | load-mode none, lazy off, share .5 |
| D | 33.19 | 17.07 | 28 / 908 | same launch arguments as C except share 0 |

A to D: 12.43x observed, confounded. C to D: 2.34x; generation samples differ. D: 27.324 s decode, 30.13 ms/token, cumulative speed 33.12–33.48 tok/s at checkpoints 101–908; no speculative implementation enabled. One long response, not an endurance suite. Prefill measured only on 28 tokens. Context configured at 2048, not validated at 128K.

## Exact historical launch configuration

```bash
./llama-server \
  -m /mnt/data/sda1/models/Qwen4-35B-A3B-IQ1_M.gguf \
  -ngl 999 -cmoe --moe-cache-mib 1000 --moe-cache-cpu-share 0 \
  --load-mode none -lzm off --host 0.0.0.0 --port 8080 \
  -fa on --jinja -t 8 -tb 8 -b 128 -ub 128 -np 1 -c 2048 \
  --reasoning off -lv 4
```

Historical bind address is recorded for fidelity; use 127.0.0.1 for new local-only tests. F16 K/V in D; do not silently add Q8 cache flags from A. No MTP. Preserve exact launch and request payload separately; historical prompt/seed not supplied, so exact output reproduction is not yet possible.

## Memory and counters

C reported CUDA_Host weights 18,737.89 MiB, CUDA0 weights 1,574.09 MiB, cache 998.23 MiB, KV 40 MiB, indexer KV 10 MiB, recurrent 63.09 MiB, compute 148.68 MiB. Main device allocations ~2,834 MiB; available device total 3,728 MiB, free 413 MiB, unaccounted 481 MiB on shutdown. Do not treat free memory as guaranteed cache headroom. Host experts and PLE are components of host weights, not additive allocations.

C: small ubatch <=8: 215,922 hits / 68,748 misses, 33,959 CPU, 75.85% hit, 25,048.94 MiB uploads; >8: 811 hits / 2,084 misses, 721 CPU, 28.01% hit, 938.55 MiB uploaded. ~13.8% expert weight capacity. These counters belong to C only; deduplicated expert lookups are not individual token-route accesses. D graph splits 42 vs C 122; nodes 5,872 vs 6,392; 901 graph reuses and 6 reallocations reported in D.

## Code review — tag b12974

[MoE implementation](https://github.com/ggml-org/llama.cpp/blob/b12974/src/llama-moe-cache.cpp), [documentation](https://github.com/ggml-org/llama.cpp/blob/b12974/docs/moe-cache.md), [tuner](https://github.com/ggml-org/llama.cpp/blob/b12974/scripts/moe-cache-tune.py).

- ClassLRU groups compatible expert layouts on each device into shared banks; slots indexed by layer/expert. Eight frequency classes; exponentially decayed usage score with half-life 128 tokens per layer, retained after eviction. Victim selected among eligible LRU heads by age divided by 2^class. Current plan's selected experts protected.
- Deduplicates expert IDs per plan, promotes hits, fills misses in sorted order, coalesces consecutive source/destination slots. Once group full, optional CPU share assigns colder misses first, with fractional carry and zero-slot constraints. CPU output added to GPU result only for hybrid path.
- Cache graph eligibility bounded by max_batch=32 and available slots; large batches use other upload/copy paths. The <=8 statistics boundary is not the eligibility threshold.
- Router IDs read back and backend synchronized before planning; async tensor writes upload weights and slot maps. Async API alone does not demonstrate overlap. Trace hook LLAMA_MOE_CACHE_TRACE records selected experts for replay; confirm syntax locally.
- With share zero, CPU miss branch is absent; fewer graph splits are consistent with removing hybrid path, not direct timing proof of synchronization savings.
- Host pinning and no lazy reads are documented mechanisms. Measure pinning, PLE residency and share independently.

## Comparison with previous work

Fork main runtime_cuda/qwen4/codec.py: existing parallel cold PLE pread and RAM buckets, ColdExpertBlobStore aligned pread and bounded host LRU. model.py: fused small-N whole-RAM GEMV path (N<=4), existing CUDA graph capture; split/prefill route copies IDs to CPU/NumPy, groups token positions by expert, calls _run_one_expert, uploads cold packed codes/scales/signs with .to(device), and may materialize decoded weights for larger batches. Full h_final passed to lm_head. Existing grouping and caching should be improved, not reinvented. No equivalent adaptive device-bank policy established on reviewed paths. Audit native format accuracy and memory before any backend replacement.

Magnitude Pascal reference remains relevant: 9.81 tok/s mean (13 short requests), prefill 15.05 at 1862 tokens, SSD/RAM/GPU staging and predictive lookahead. Different machine, formats and context; no direct speedup claims across engines.

[Cavemanmining reference](https://gist.github.com/Cavemanmining/ec39cc29b95909b529c5740d15d53b1e): 1660 Super 6 GB, PCIe Gen3 x4, 48 GB DDR4-2133, i5-11600KF, Q4_K_M plus separate MTP head, mmap, 2 GB cache, share .99; reported warm code 42.75 tok/s, six-run average 41.55. Different conditions, no direct ranking. Our negotiated PCIe width unknown.

## Design direction

Use llama.cpp as reference and near-term experimental execution backend; keep native LAMQ as compact-format research arm. No wholesale rewrite until matched quality/memory/performance evidence. Separate weight residency, compute placement and scheduling. RAM-resident PLE and expert weights when feasible; bounded pinned staging otherwise, persistent GPU packed banks, policy trace/replay, optional prefetch. Optimize prefill separately: grouped expert GEMM already exists conceptually, improve transfer amortization, avoid full matrix materialization, route synchronization and output-head waste. Study large-batch path in llama.cpp before adding novel scheduling. Long context competes for RAM and GPU cache; measure actual bytes per token. F16 KV+indexer at 2K reported 50 MiB: linear extrapolation only, ~3.125 GiB at 128K, ~6.25 GiB at 256K, excluding recurrent state and workspace; actual layout may differ.

Potential differentiators: adaptive cache bank allocation by measured miss cost, trace-driven policy, separate prefill/decode placement, independent PLE quantization/residency, portable low-VRAM state and quality-aware quantization. Compare to existing upstream capabilities before claiming novelty. MTP 40–50 tok/s is an exploratory target, not a result.

## Next steps

See BENCHMARK_PROTOCOL.md. Preserve historical Magnitude and native experiments in README and git history. No runtime patch is claimed by this document.
