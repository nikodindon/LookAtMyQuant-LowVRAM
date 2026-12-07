<div align="center">

# LookAtMyQuant · LowVRAM

**Less VRAM. More intelligence. Fast prefill, long context.**

![Status](https://img.shields.io/badge/status-experimental-orange)
![Pascal](https://img.shields.io/badge/Pascal-SM61-76B900)
![VRAM](https://img.shields.io/badge/VRAM-4%20GB-blue)
![Context goal](https://img.shields.io/badge/context%20goal-128K%20to%20256K-purple)

A low-VRAM inference research project originating as an experimental adaptation of [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) for memory-constrained NVIDIA GPUs.

[Roadmap](ROADMAP.md) · [Benchmark protocol](BENCHMARK_PROTOCOL.md) · [33.19 tok/s milestone](research/2026-12-07-llamacpp-baseline.md) · [Experimental baseline](#first-success) · [Reproduce](#reproduce) · [Original documentation](README.upstream.md)

</div>

## Why this project?

**December 2026 repositioning:** fitting a 35B MoE into 4 GB of VRAM is no longer the main goal. The project aims to make Qwen4 35B-A3B a practical daily local coding and chat model on older GPUs, with fast prompt ingestion, sustained decoding and very long context stored primarily in host memory.

Our historical Qwen3.6 35B Q3 setup on a GTX 1050 Mobile / 16 GB RAM achieved approximately 10–12 tok/s decode and 150–200 tok/s prefill with llama.cpp (`-ngl 99 --n-cpu-moe 40`). Large contexts were possible in host RAM at reduced speed. These are operator-reported historical measurements, not controlled comparisons. Qwen4 is considered a more capable target by the project owner, but its additional architectural complexity (N-gram/Engram-like memory, sparse attention, recurrent state and hyper-connections) requires profiling rather than assumptions about the bottleneck.

### Primary target

| Component | Target |
|---|---|
| GPU | GTX 1650 Super, Turing, 4 GB GDDR6 |
| CPU | Ryzen 5 1600 AF, 6 cores / 12 threads |
| Host RAM | 32 GB |
| Storage | SSD to be installed; cold weights and optional state spill |
| Secondary test platform | GTX 1050 Mobile, 16 GB RAM, NVMe, Pascal |
| Workload | Qwen4 35B-A3B, local chat and coding agents (OpenCode, optionally Genesis) |

### December 7 breakthrough: 33.19 tok/s on the target GPU

Using stock llama.cpp b12974 (local reported SHA 72a780e), CUDA, Bartowski Qwen4 IQ1_M (20.29 GiB), 32 GB RAM and HDD, the target GTX 1650 Super delivered 33.19 tok/s over 908 generated tokens, with 28 prompt tokens at 17.07 tok/s, 2K configured context, F16 KV and no MTP. This is an external reference, not a feature delivered by this fork. Earlier runs: 2.67, 4.67, 14.17 tok/s. The best setup uses host-resident PLE and experts, pinned host allocation and a 1,000 MiB dynamic GPU expert cache with CPU miss share zero. The change from share .5 to zero coincided with graph splits falling from 122 to 42; causal timing breakdown remains open.

The key design principle is to decouple **weight residency from compute placement**. GPU-first expert execution is the leading policy for this machine, not universally optimal. Prefill remains the primary unsolved problem; the 28-token measurement does not establish long-prompt throughput. Quality of IQ1_M versus higher quantizations and long context remain unvalidated.

Read the [detailed research note, exact reference command and code comparison](research/2026-12-07-llamacpp-baseline.md) and [automated benchmark protocol](BENCHMARK_PROTOCOL.md). Preserve the earlier native and Magnitude experiments as independent historical baselines.

### Research targets (not delivered features)

| Metric | Initial | Advanced | Stretch |
|---|---:|---:|---:|
| Uncached prefill | 30 tok/s | 75 tok/s | 150–200 tok/s |
| Short-context decode | Reproduce ~33 tok/s reference | 40 tok/s | 50 tok/s (MTP optional) |
| Total context | 8–32K | 64–128K | 256K (262,144 tokens) |
| Weights | IQ1_M reference / compact native | IQ2/Q2 with matched quality tests | Higher quality if memory permits |

Final long-context goals are **131,072 and 262,144 total tokens**, with host-resident attention/index/recurrent state as appropriate and bounded GPU staging. Slower generation at long context is acceptable; correctness, stability, no silent truncation and usable memory consumption matter more than maintaining peak short-context speed. A fast cold prefill and efficient reuse of existing conversation state are separate requirements.

### Reference experiment: Magnitude 0.3.18

On the secondary GTX 1050 / 16 GB / NVMe platform, Qwen4 UD-Q2_K_XL (28.6 GB reported), Vulkan, 32K configured, no speculative drafter:

- 13 completed short decode trials: mean 9.81, median 10.30, maximum 10.39 tok/s.
- Prefill: 3.46 tok/s at 35 tokens; 12.24 at 482; 15.05 at 1,862 (TTFT 123.80 s).
- GPU activity averaged 97.72% prefill and 87.17% decode; this is temporal activity, not achieved FLOPS.
- Decode PCIe RX ~3.4 GB/s; SSD reads ~58.86 MB/s. Disk reads correlated negatively with throughput, but causality is not isolated.
- Nominal 4K prefill timed out; GPU remained active after HTTP cancellation. Thermal guard stopped another run at 85°C.
- Prefix cache was not demonstrated: repeated 35-token requests had zero reused tokens. Source inspection reported an adaptive nominal 64-token threshold; longer controlled tests are needed.
- No completed 512-token endurance run, no controlled cross-engine comparison, no validated 128K/256K context.

Reference: [Magnitude source revision](https://github.com/magnitudedev/magnitude/tree/b921e76d6ed7f79ba9307a96828dc8b9b0ddfa40). The figures above are from the local OpenCode research campaign; raw logs are not published in this repository yet.

### Engineering direction

Prioritize profiling and bounded, batched prefill: separate N-gram gathers, sparse attention, recurrent updates, expert dispatch, quantized GEMM and output projection. Experiment with grouping tokens by expert, microbatch sizes and CPU/GPU placement. Optimize decode separately through hierarchical expert caches, reusable staging buffers and asynchronous transfers. Preserve exact model semantics and validate deterministic outputs before claiming speedups.

Study Magnitude, llama.cpp (including relevant experimental forks) and LookAtMyQuant as reference implementations. Stock llama.cpp is now the near-term execution and optimization reference; the native LookAtMyQuant path remains a compact-format research arm. The current fork is a research laboratory, not a commitment to a specific backend. Select the eventual architecture using controlled benchmarks, compatibility and licensing. No third-party code reuse without license review and attribution.

This is experimental software, not a production-ready runtime.

## First success

On December 6, 2026, the upstream runtime generated 16 tokens on a GTX 1050 Mobile with a one-token raw prompt. No custom LowVRAM patch was required for this baseline.

| Component | Observed configuration |
|---|---|
| GPU | NVIDIA GTX 1050 Mobile, Pascal SM61, 4 GB |
| Host | Linux Mint, 16 GB RAM, NVMe SSD |
| Python | 3.12 |
| PyTorch | 2.14.0+cu126 |
| CUDA | 12.6 |
| Triton | 3.8.0; elementary kernel test passed |
| Runtime | LookAtMyQuant 0.5.1 (reported environment) |
| Model | [Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB) |
| Model download | 18.6 GB reconstructed (reported by downloader) |
| Router | stock |
| Prompt | Bonjour, raw, 1 token |
| Generation | 16 tokens, 0.6 tok/s |
| Desktop | graphical session not stopped |

```text
,
Je me suis rendue compte que ma carte SD ne se lisait
[prompt=1 tok (0.0 tok/s) | gen=16 tok (0.6 tok/s) | stop=length]
```

This establishes minimal generation, not chat quality or maximum context length. The reported prompt throughput is not a useful performance measurement.

## Known failure

A normal chat prompt in stock mode failed before the first generated token:

```text
lm_head -> _packed_matvec_or_matmul -> decode_trellis -> trellis_states
CUDA out of memory. Tried to allocate 256.00 MiB.
GPU capacity: 3.94 GiB; free: 68.62 MiB.
PyTorch allocated: 3.26 GiB; reserved but unallocated: 300.24 MiB.
```

The leading hypothesis is a multi-token prefill path that materializes large temporary tensors. The successful run changed both the prompt and the allocator configuration, so their individual effects remain unisolated.

## Reproduce

Use an isolated Python environment. The following configuration was observed working; package availability and compatibility may vary. Record the exact upstream commit before benchmarking.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install 'lookatmyquant[cuda] @ git+https://github.com/ShinMegamiBoson/lookatmyquant.git'
pip install --force-reinstall torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
```

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
lamq generate shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB \
  --device cuda --engine triton --router-mode stock \
  --raw --max-tokens 16 --stats -p 'Bonjour'
```

## Target memory architecture

```mermaid
flowchart TD
  GPU["GPU / 4 GB VRAM: hot weights and bounded compute buffers"]
  RAM["Host RAM / 32 GB: proposed long-context state and expert staging"]
  SSD["NVMe: cold expert weights"]
  GPU <--> RAM
  RAM <--> SSD
```

This diagram describes the target, not features already implemented in the fork.

## Roadmap at a glance

- [x] Minimal CUDA generation on Pascal
- [x] External Magnitude reference campaign on Pascal (short decode and partial prefill)
- [x] External llama.cpp 33.19 tok/s single-run target-machine milestone
- [ ] Reproduce milestone under controlled requests and profile long prefill
- [ ] Trace/replay ClassLRU and compare cost-aware bank allocation and GPU-first scheduling
- [ ] Reproducible target-machine benchmark matrix and component profiling
- [ ] Fast prefill and prefix-state reuse for coding agents
- [ ] Bounded prefill and last-token-only logits where appropriate
- [ ] Blockwise or fused low-memory output projection
- [ ] Host-resident KV cache and optional quantization
- [ ] Progressive validation through 128K and 256K context
- [ ] Compare against llama.cpp on equivalent hardware and model settings

See [ROADMAP.md](ROADMAP.md) for milestones and acceptance criteria.

## Credits

Original runtime: [ShinMegamiBoson / LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant). The original documentation is preserved in [README.upstream.md](README.upstream.md). Model weights remain subject to their own terms. This effort aims to contribute compatibility and memory improvements upstream when appropriate.
