<div align="center">

# LookAtMyQuant · LowVRAM

**Big models. Small GPUs. Second life for old hardware.**

![Status](https://img.shields.io/badge/status-experimental-orange)
![Pascal](https://img.shields.io/badge/Pascal-SM61-76B900)
![VRAM](https://img.shields.io/badge/VRAM-4%20GB-blue)
![Context goal](https://img.shields.io/badge/context%20goal-128K-purple)

An experimental adaptation of [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) for memory-constrained NVIDIA GPUs.

[Roadmap](ROADMAP.md) · [Experimental baseline](#first-success) · [Reproduce](#reproduce) · [Original documentation](README.upstream.md)

</div>

## Why this project?

Can a decade-old GPU run a 35-billion-parameter MoE model by treating VRAM, system RAM and NVMe as a coordinated memory hierarchy? Our initial experiment says yes for a minimal completion. Practical chat, long contexts and performance optimization remain open engineering challenges.

This is an experimental effort, not a production-ready runtime or a claim that every 4 GB GPU is supported. Preserve upstream attribution and licensing; consult the upstream license before distributing modifications.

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
  RAM["Host RAM / 16 GB: proposed KV cache and expert staging"]
  SSD["NVMe: cold expert weights"]
  GPU <--> RAM
  RAM <--> SSD
```

This diagram describes the target, not features already implemented in the fork.

## Roadmap at a glance

- [x] Minimal CUDA generation on Pascal
- [ ] Reproducible benchmark matrix and memory profiling
- [ ] Bounded prefill and last-token-only logits where appropriate
- [ ] Blockwise or fused low-memory output projection
- [ ] Host-resident KV cache and optional quantization
- [ ] Progressive validation through 128K context
- [ ] Compare against llama.cpp on equivalent hardware and model settings

See [ROADMAP.md](ROADMAP.md) for milestones and acceptance criteria.

## Credits

Original runtime: [ShinMegamiBoson / LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant). The original documentation is preserved in [README.upstream.md](README.upstream.md). Model weights remain subject to their own terms. This effort aims to contribute compatibility and memory improvements upstream when appropriate.
