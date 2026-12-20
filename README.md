# mi250-opt — Bare-Metal CDNA2 (`gfx90a`) Inference Stack for 748B DeepSeek-V4.1-Flash

> Companion code repository for **SYBILA Issue 00: *Between Dimensions — Software Ceilings & Silicon Limits***
> Full engineering monograph, interactive zero-JS Bauhaus roofline charts, and head-to-head vs `arXiv:2609.15627v1`: **[sybila.is/00/](https://sybila.is/00/)** ([RU](https://sybila.is/ru/00/)).

Turnkey Wave 0 → 16.5 bare-metal inference stack serving **748B `DeepSeek-V4.1-Flash`** (`552B` MXFP4 MoE + `196B` CPU Engram + 32-layer ViT) on **4× AMD Instinct MI250 (`8× gfx90a`) power-capped at 400 W/card**:

- **412.2 tok/s** single-stream C1 decode (`T=0.0`) · **360.1 tok/s** lossless stochastic (`T=1.0, p=0.95`) · **1,668.9 tok/s** (`B16`)
- **16,536 tok/s** `16×8K` prefill @ 400 W · **17,071 tok/s** `524K` @ 560 W · **12,708 tok/s** native **1,048,576-token** context (**33/33 NIAH PASS**)
- **97.6–99.5%** of physical 400 W CDNA2 MFMA ceiling & up to **1,525 GB/s** HBM2e (`Cijk_ = 0` — zero rocBLAS/Tensile on decode)

---

## Quickstart (Self-Host on 4× MI250 in 4 Commands)

Requirements: Linux host with **4× AMD Instinct MI250 (`8× gfx90a`)**, ROCm KFD driver, Docker, a ROCm 10 / vLLM+AITER `gfx90a` image, and local `DeepSeek-V4.1-Flash` weights.

```bash
# 1. Configure MODEL_DIR and VLLM_IMAGE
cp .env.example .env
$EDITOR .env

# 2. Verify GPUs, NUMA nodes, Docker image, and weights (+ optional host tuning)
chmod +x mi250-opt.sh
./mi250-opt.sh check
sudo ./mi250-opt.sh host-tune      # DPM high, 400 W PPT cap, THP within_size

# 3. Compile all 22 HIP/C .so libraries + 36 Level-3 AMDGCN .hsaco kernels into ./build/opt_v5/
./mi250-opt.sh build

# 4. Launch Wave 16.5 OpenAI-compatible server (1M context, ViT DP8, 128 GiB CPU KV, VGPR-Markov)
./mi250-opt.sh serve
./mi250-opt.sh status              # Wait for 200 OK on http://127.0.0.1:18141/health
./mi250-opt.sh bench               # Run sanity throughput benchmark
```

Optional: run the quiet `36–50% PWM` fan & V/F thermal daemon (`Supermicro H12 BMC` + `4× MI250`):
```bash
sudo ./mi250-opt.sh afterburner
```

---

## Repository Structure

```text
mi250-opt/
├── mi250-opt.sh        # Turnkey CLI: check | host-tune | build | serve | status | logs | stop | bench | afterburner
├── .env.example        # All tunable parameters (MODEL_DIR, VLLM_IMAGE, port, 1M ctx, CPU offload, Sliding-K)
├── kernels/
│   ├── asm_gen/        # Level-3 AMDGCN (gfx90a) assembler & 36 .hsaco MXFP4/MXFP8/BF16 generators
│   ├── hip/            # 22 custom HIP & C kernels (Wave 16.5 VGPR-Markov, ViT v14, paged FP8 1M, xGMI AR+mHC, shm_scatter.c)
│   ├── vllm_patches/   # Targeted ROCm/vLLM quantization, platform & TopK patches
│   └── build_all.sh    # One-command compiler for all 22 .so + 36 .hsaco
├── overlays/           # Complete set of 29 zero-copy read-only vLLM runtime overlays (mounted automatically by mi250-opt.sh)
├── host/               # mi250_afterburner.py, configure_mi250_host.sh, OpenAI/Anthropic gateway & key manager
└── benchmarks/         # End-to-end throughput, 1M NIAH, CPU offload eviction, Vision, and Wave 16.5 bit-exactness suites
```

## Key Subsystems

- **`kernels/asm_gen/mxfp4_decode_asm.py` & `mxfp4_prefill_v13_asm.py`** — Zero-LDS `v_perm_b32` E2M1 unpack (`1.75` VALU/weight), `s_load_dwordx16` scalar activation fast-path (`0 VMEM` on `cnt==1`), 1-cycle E8M0→FP32 shift, `56 VGPR + 8 AGPR = 8 waves/SIMD`, `slc` L2 bypass, and register-only `ds_bpermute_b32` SwiGLU epilogue.
- **`kernels/hip/markov_prob_v16.hip`** — Wave 16.5 persistent `101-CTA × 256` HIP + direct 3-hop xGMI probabilistic Markov kernel (`224 VGPR / 0 AGPR / 0 spill`, `56×` fewer `w2` HBM reads, bit-exact in-VGPR Gumbel in `+3.5 µs`, `116.2 µs` total).
- **`kernels/hip/hip_sparse_attn_prefill_paged_v12.hip` & `hip_fp8_mqa_logits_v12.hip`** — Zero-workspace paged FP8 1M attention + 64× candidate indexers + wave-aligned MQA (`126.4 / 127.0 TFLOPS` = **99.5%** of 400 W MFMA).
- **`kernels/hip/hip_vit_v14.hip`** — Fused Vision Tower kernels (up to `22×` over PyTorch, `83.2 ms/img` under DP8).
- **`overlays/rocm_cpu_offload.py` & `kernels/hip/shm_scatter.c`** — `128 GiB` single-copy `/dev/shm` ARC cold KV offload (`10.9×` 131K reload, Rank-0 `4×32 MiB` pinned bounce pool cutting D2H host blocking `24.5×`).
- **`host/mi250_afterburner.py`** — Linux daemon enforcing a quiet `36–50% PWM` fan plateau (`~6,300–8,500 RPM`, avoiding `+400–550 W` cubic fan waste) with dynamic `SCLK` V/F scaling at full `1,600 MHz MCLK`.

## License

[MIT](LICENSE) — © 2026 [SybilaRnD](https://github.com/SybilaRnD) · [sybila.is](https://sybila.is)
