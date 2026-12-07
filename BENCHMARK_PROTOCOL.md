# Benchmark and regression protocol — 2026-12-07

Reference: [33.19 tok/s experiment](research/2026-12-07-llamacpp-baseline.md). This is a proposed automated protocol, not an already executed suite.

## 1. Freeze the reference

On the target PC archive `git rev-parse HEAD`, `git status --short`, compiler/CMake settings, binary SHA256, GGUF SHA256, exact launch arguments, driver, RAM speed/channels, PCIe negotiated width/gen under load, available memory and disk. Capture `llama-server --help` and tuner help. Use localhost for fresh runs. Do not expose keys. Keep the 2K/F16/no-MTP/share=0/1000 MiB reference unchanged. Capture exact original request if available; otherwise create a new fixed request and label it a new reference. Fix temperature=0, seed, prompt, max tokens and cache settings. Preserve original historical measurements separately.

## 2. Automated harness

One server per configuration, sequential requests; wait for healthy/ready with a deadline. Use Python subprocess + HTTP SSE or native completion API, timestamp with monotonic clock, capture raw events and server timings. Save launch metadata, request, response, finish reason, actual input/output token counts, prompt and decode timing, TTFT and first useful text. Record server logs including cache counters after clean shutdown. Capture nvidia-smi, PCIe throughput/link, temperature/clocks, CPU load by thread, PSS/RSS, MemAvailable, swap-in/out, I/O and faults at 1 s intervals. Separate setup, prefill, decode and idle. No concurrent models, no system cache dropping, no unsafe overrides. Abort on thermal/memory pressure and verify GPU idle after cancellation. Reuse earlier Magnitude scripts where applicable but do not assume identical API timing definitions.

Use fixed prompt corpus: conversation, code, math, translation and varied realistic long documents. Repeat >=3 independent blocks, randomize order where practical, distinguish runtime cold, expert warm, prefix warm and page cache. Use >=512 and >=1024 generated tokens where feasible; report early stop separately. Record median, range, throughput weighted by time, and per-run details. Exact source prompt missing for historical 33.19 result; do not call a new sampled workload a bit-for-bit replication.

## 3. Prioritized matrix

1. Reproduce 1000 MiB cache, share 0, load none, lazy off, 2K, F16 KV, 128 batch/ubatch, no speculation; measure D-specific cache counters. Check negotiated PCIe and actual disk reads.
2. Prefill scaling first: 128/512/2048/4096/8192/16384 actual prompt tokens; use short output and context >= input+output. Establish matched context baseline before sweeping batch/ubatch 128/256/512/1024, plus smaller values when needed. Measure uncached prompt, prefix reuse separately. Compare forced MMQ build only if CMake option is present; same commit and model, separate binary, no hardware changes.
3. Cache size: 0/256/512/768/1000/1100/1250/1400 MiB, stop before memory pressure, use feasible points only. CPU share: 0/.05/.10/.25/.5/.75/.99/1, fixed cache and load mode. Prefer a small initial grid then refine; use official `scripts/moe-cache-tune.py` at pinned revision (verify help, stop existing server before tuner; limit max MiB). Validate its predictions on held-out workloads.
4. Loading: compare mmap vs none, then mlock/dio only if supported and safe. Compare lazy off/on only with compatible modes, control disk and page cache state. Sweep threads 2/4/6/8/12 and batch threads separately.
5. Long context: 8/16/32/64/128/256K total tokens. Compare F16/Q8/Q4 state where supported, GPU vs host offload, budget expert cache accordingly. Test retrieval at multiple depths and continuation; report actual token count, state bytes, TTFT, decode at depth, memory and truncation. Lower speed acceptable. Do not infer native 1M implies capacity on this machine.
6. Quantization: IQ1_M reference, IQ2/Q2 then higher formats if feasible. Record true BPW and separate PLE/expert tensor formats, matched quality tests (code assertions, arithmetic, JSON, retrieval, instructions). Do not attribute speed to backend across different weights.
7. MTP: only after non-spec baseline stable; measure acceptance, draft/verify cost, total throughput and quality. 40–50 tok/s stretch, not measured.
8. Pascal: use compatible compact model or bounded host/SSD staging; 20.29 GiB model does not fit entirely in 16 GB RAM. Reuse Magnitude reference, compare same model only when feasible.

## 4. Trace-driven research

Inspect tag b12974 cache and tuner. Use documented LLAMA_MOE_CACHE_TRACE hook after checking exact local implementation; traces can contain workload-derived information, keep private/sanitized. Replay same routes offline for LRU, ClassLRU, LFU, alternate half-lives, cost-aware per-group banks, prefill/decode policies and oracle upper bound (offline only). Compare hits, missed bytes, evictions, deadline misses and predicted costs; validate winners on real execution, not just hit rate. Profile routing readback, graph splits, sync, DMA and kernels; instrument Engram gather separately. Explore asynchronous lookahead with bounded speculative transfers and no changed model outputs.

## 5. Acceptance

Store JSONL raw, CSV summary, exact configs and logs under a separate run directory, never overwrite historical runs. Proposed regression gate after establishing a controlled reference: median short-context decode within 5% of measured new reference, no OOM or silent truncation, no meaningful quality regression, stable memory, reliable cancel, and improvement in target metric. Compare 33.19 as historical aspirational floor, not a statistically established threshold. Prefill goals 30/75/150–200 tok/s at representative 1K–4K uncached prompts; separate 128K/256K capacity gates. A new optimization must demonstrate advantage over stock llama.cpp at matched model, task, hardware and settings.

## 6. Backend decision gate

Use stock llama.cpp as near-term daily-driver and optimization reference; develop changes in isolated branches. Keep native LookAtMyQuant as compact-format research arm; investigate integration via a separate execution adapter rather than mixing incompatible weights or runtime internals. Choose a long-term engine only after measured matched quality, memory, prefill and decode. Verify licenses and upstream contribution options before reuse. No code change or benchmark execution implied by this protocol.
