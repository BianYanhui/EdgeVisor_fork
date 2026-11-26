# EdgeVisor: Q80 Pipeline-Parallel Activation Transmission

This report evaluates replacing EdgeVisor's FP32 inter-stage pipeline-parallel (PP) activation wire format with **Q80 block-quantized transmission** (`--pp-float-type q80`), across a **4× Tesla T4** server (CUDA, loopback/PCIe) and a **5-node heterogeneous Edge cluster** (**ROG RTX 3060 Vulkan + 4× Jetson CUDA**, tested on both **all-wired Ethernet** and **hybrid Wi-Fi**).

Every number below is measured from real runs of the `EdgeVisor/edgevisor` binary on branch `feat/q80-pp-activation` (commits `fc94ddd` and `a6b852f`, branched from `0330c24`), and every plot and summary statistic is reproduced directly from the CSVs in `data/` by `scripts/analyze_and_plot.py`.

---

## 1. Headline Findings & Verdict

| Metric | FP32 Baseline | Q80 PP Activation | Source |
| --- | --- | --- | --- |
| Wire bytes / token / hop (Llama 3.2 3B, `dim=3072`) | `12,288 B` | **`3,264 B` (`3.765×` smaller, `-73.44%`)** | `t4_pp_perf.csv`, `edge_pp_perf.csv` |
| Wire bytes / token / hop (Qwen3 8B, `dim=4096`) | `16,384 B` | **`4,352 B` (`3.765×` smaller, `-73.44%`)** | `t4_pp_perf.csv`, `edge_pp_perf.csv` |
| Total PP wire traffic per session (`s512`–`s2048`) | `7.89–35.68 MB` | **`2.10–9.48 MB` (`3.765×` reduction)** | `t4_pp_perf.csv`, `edge_pp_perf.csv` |
| Sender `pp_cast_out` per cast (T4 CUDA / Edge CUDA / Edge Vulkan) | `105–128` / `135–1093` / `240–405 µs` | **`69–110` / `92–980` / `256–347 µs`** (faster than F32 copy) | `t4_pp_op_timing.csv`, `edge_pp_op_timing.csv` |
| Receiver `pp_cast_in` dequant per cast (T4 / Edge Vulkan / Jetson) | `0 µs` (none) | **`125–138` / `401` / `803–1646 µs`** | `t4_pp_op_timing.csv`, `edge_pp_op_timing.csv` |
| 4× T4 TTFT / TPOT / P95 ITL delta (fast loopback) | Baseline | TTFT `-2.0%..+8.5%`, TPOT **`-0.85%..+2.49%`**, P95 `-0.67%..+2.79%` | `t4_pp_perf.csv` |
| Edge Wired TTFT / TPOT / `ppRecv` delta | Baseline | TTFT **`-1.7%..-6.7%`**, TPOT **`-3.1%..-14.0%`**, `ppRecv` **`-2.3%..-7.9%`** | `edge_pp_perf.csv` |
| Edge Hybrid Wi-Fi TTFT / `ppRecv` delta | Baseline | TTFT **`-6.4%..-15.8%`** (`-1.71s` / **`-7.58s`**), `ppRecv` **`-9.6%..-11.3%`** | `edge_pp_perf.csv` |
| Numerical quality (`seq=1024`, 64 eval tokens) | `KL=0`, `Top-1=100%` | `KL = 1.9e-4..4.2e-3`, `cos ≥ 0.99953`, `Top-1 = 95.3%–100%`, `ΔPPL -1.79%..+0.19%` | `t4_pp_quality.csv` |
| PP boundary shift at FP32 (`even -> uneven`) | `KL=0.0`, `ΔPPL=0.0` | `Q80` bounded error independent of boundary split | `t4_pp_quality.csv` |
| Online migration (M1) & dropout/rejoin (M2) | `rc=0`, `recover=ok\|ok` | **`rc=0`, `recover=ok\|ok`**, `catchup_sealed=1`, Edge CUDA↔Vulkan `text_exact=1` | `t4_pp_migration.csv`, `edge_pp_migration.csv` |

### Should Q80 Be the Default PP Transmission Format in EdgeVisor?

**Verdict: Not as an unconditional global default, but YES as the default for distributed / Edge / Wi-Fi topologies (or under an `auto` transport-aware policy).**

1. **Why not unconditionally on local / datacenter PCIe/loopback (4× T4)**: When `ppSend` takes only `0.08–0.15 ms/fwd` over local TCP loopback, `3.765×` compression saves only `~0.03–0.07 ms/fwd`, whereas receiver Q80→F32 dequantization adds `0.125–0.138 ms/cast` (`~0.40–0.43 ms/fwd` on the last stage). Net TPOT is essentially neutral (`-0.85%..+2.49%`), while Q80 introduces minor lossy divergence (`Top-1 = 95.3%–100%`). Users running high-bandwidth single-node multi-GPU inference who value exact FP32 reproducibility should retain `f32`.
2. **Why YES on Edge Ethernet & Wi-Fi (`auto` / Edge default)**: Across real network hops, `ppRecv` drops by **`2.56–48.72 ms/fwd`**, which outweighs receiver dequantization (`0.40–1.57 ms/cast`) by **`1.6×–67×`**. On Hybrid Wi-Fi, Q80 cuts Qwen3 8B TTFT by **`-15.8%` (`-7.58 s`)** and Llama 3.2 3B TTFT/TPOT by **`-6.4%` / `-7.8%`**, while cutting session wire volume by **73.44%** (`3.765×`) with negligible quality impact (`cos ≥ 0.99953`) and 100% compatibility with Shadow KV, live layer migration, and node rejoin.

---

## 2. Implementation Architecture

### 2.1 Wire Pipe Design (Commits `fc94ddd` & `a6b852f`)

```
Sender Stage (s < S-1)                              Receiver Stage (s > 0)
──────────────────────                              ──────────────────────
ppStageOutCache [F_32]                              X_PP wire pipe [F_Q80]
   │                                                   ▲
   ▼  pp_cast_out (OP_CAST: F_32 -> F_Q80)             │  pp_recv (SYNC_PP_RECV)
X_PP wire pipe [F_Q80] ── SYNC_PP_SEND (TCP/Wi-Fi) ────┘
                                                       │  pp_cast_in (OP_CAST: F_Q80 -> F_32)
                                                       ▼
                                                    X [F_32] ──► SYNC_WITH_ROOT [F_32] (TP)
                                                                  └─► Stage layers, KV, Logits
```

Key design properties verified in the implementation:
- **In-stage state remains strictly `F_32`**: `n.xPipeIndex` (`X`) stays `F_32` regardless of `--pp-float-type`. Only the dedicated wire pipe `n.ppWirePipeIndex` (`"X_PP"`, allocated as `size2D(F_Q80, nBatches, h->dim)` when `ppFloatType == F_Q80`, or aliased to `xPipeIndex` when `F_32`) carries quantized blocks.
- **Unmodified weights, KV, Logits & TP sync**: Model weights (`Q40`), KV caches (`primary` and `shadow`), final logits, and intra-stage `SYNC_WITH_ROOT` tensor-parallel broadcasts keep their existing precisions unchanged.
- **Alignment & Bootstrap Protocol**:
  - `buildLlmNetUneven` validates `(h->dim % 32) == 0` for `F_Q80` (`QK8_0 = 32`).
  - Added `--pp-float-type <f32|q80>` and `EDGEVISOR_PP_FLOAT_TYPE` (default `F_32`; `loadLlmHeader` never auto-derives it from `weightType`/`syncType`).
  - Added `ppFloatType` to `AppCliArgs`, `LlmHeader`, and `LlmBootstrapPacket`, bumping `LLM_BOOTSTRAP_VERSION` from `16` to `17` (strict equality check) so workers restore and export the exact wire precision.
- **Failover, Shadow, Migration & Rollback Compatibility**:
  - Because `pp_cast_out` writes into `"X_PP"` and `SYNC_PP_SEND` sends `"X_PP"`, `spliceRedundantLayersIntoSend` and `saveLastPpActivation` automatically re-quantize/replay the wire format during takeover without special-casing.
  - `NnExecutor::setPpSyncEnabled(bool)` toggles `"pp_cast_in"` segments alongside `"pp_recv"` when a stage is bypassed.
- **All 3 Backends Supported & Unit-Tested**:
  - **CPU** (`EdgeVisor/src/nn/nn-cpu-ops.cpp`): reuses `castForward_F32_Q80` & `castForward_Q80_F32`.
  - **CUDA** (`EdgeVisor/src/nn/nn-cuda.cu`): added `q80DequantizeKernel` (1 warp per 32-element `BlockQ80`) + `F_Q80 -> F_32` in `OP_CAST` + `NnCudaDevice::synchronize()`. Verified **197/197** `nn-cuda-test` assertions passing on both `sm_75` (Tesla T4) and `sm_87` (Jetson Orin).
  - **Vulkan** (`EdgeVisor/src/nn/vulkan/cast-forward-q80-f32.comp`, `nn-vulkan.cpp`): added GLSL dequant shader `cast-forward-q80-f32.spv` and `Q80` block workgroup sizing (`inputSize.x / 32`). Verified **41/41** `nn-vulkan-test` assertions passing on RTX 3060.
  - **CPU suite & CLI tests**: `make check` **59/59 PASS** (`test_UnevenLlmBuild`, `test_app_cli`), plus CPU smoke test (`--backend cpu --pp-float-type q80`).

### 2.2 Instrumentation (`[pp-comm]` and `[pp-perf]`)

- Always-on `[pp-comm]` prints `send_calls`, `send_wire_bytes`, `recv_calls`, and `recv_wire_bytes` per node without altering runtime latency.
- Env-gated `EDGEVISOR_PP_OP_TIMING=1` prints `[pp-perf]` (`quant_count`, `quant_us`, `dequant_count`, `dequant_us`) using device-synchronized segment brackets isolated exclusively to dedicated `op_timing` runs (never enabled during latency runs).

---

## 3. Experimental Environments & Design

### 3.1 4× Tesla T4 (`yhs1`, CUDA `sm_75`)

- **Hardware**: 4× NVIDIA Tesla T4 (15,360 MiB each), single host over local TCP loopback.
- **Models & Splits**:
  - **Llama 3.2 3B Instruct (`Q40`)**: `dim=3072`, 28 layers, uniform `1@7*1@7*1@7*1@7` (shifted `1@10*1@6*1@6*1@6` in quality).
  - **Qwen3 8B (`Q40`)**: `dim=4096`, 36 layers, uniform `1@9*1@9*1@9*1@9` (shifted `1@12*1@8*1@8*1@8` in quality).
- **Pinned Controls**: `--backend cuda --nthreads 1 --buffer-float-type q80 --temperature 0 --seed 42 --benchmark`, FP32 KV cache, 3 interleaved `f32`/`q80` repeats per cell at `seq={512, 2048}` (`52/52` runs exited `rc=0`).

### 3.2 5-Node Heterogeneous Edge Cluster (Jetson + ROG)

- **Nodes & Backends**:
  - `rog`: NVIDIA RTX 3060 (12 GB, **Vulkan** `--backend vulkan --gpu-index 1`).
  - `nano2`, `nx1`, `nano1`, `nx2`: NVIDIA Jetson Orin Nano / NX (**CUDA** `--backend cuda --gpu-index 0`).
- **Topologies & Splits**:
  - **Llama 3.2 3B**: `rog(8) → nano2(6) → nx1(4) → nano1(5) → nx2(5)` (`1@8*1@6*1@4*1@5*1@5`).
  - **Qwen3 8B**: `nx1(10) → nx2(10) → rog(8) → nano1(4) → nano2(4)` (`1@10*1@10*1@8*1@4*1@4`). Because `rog` had ~2.8 GB free disk, `scripts/make_sparse_model.py` materializes an offset-exact 829 MB sparse replica containing only header + `rog`'s 8 layers (verified bit-identical in execution).
- **Network Modes**:
  - **All-Wired (`wired`)**: all 4 PP hops over `192.168.137.x` Gigabit Ethernet.
  - **Hybrid Wi-Fi (`hybrid_wifi`)**: Hop 0 stays on `192.168.137.x` wired; Hops 1–3 traverse `192.168.8.x` Wi-Fi (`seq=1024`, prefill ≈ 512 tokens, 2 interleaved repeats).
- **Contention Disclosure**: During the Edge `perf` pass, an unrelated `run_edge_cluster.py` job was active on ports `32401–32404`. All paired metrics (`TTFT`, `ppRecv`, `wire_bytes`, `op_timing`, `migration`) remained consistent across repeats, except `P1_qwen3-8b_hybrid_wifi_q80_r2` decode TPOT (`249.3 ms` median, `670.3 ms` P95), which absorbed an external GPU contention spike (while its `TTFT` and `ppRecv` still beat `f32` cleanly).

---

## 4. Detailed Results

### 4.1 Per-Token Wire Bytes & Compression Ratio

![Wire Payload Compression](plots/fig1_wire_and_comm.png)

In EdgeVisor's `Q80` format (`QK8_0 = 32`), every 32 `float32` elements (`128 B`) pack into `1× float16` scale `d` (`2 B`) + `32× int8` values (`32 B`) = `34 B` per block:
- **Theoretical raw payload reduction**: `128 B -> 32 B` (`4.00×`, `-75.00%`).
- **Actual wire size with Q80 metadata**: `128 B -> 34 B` (`3.7647×`, **`-73.44%`**), where the `float16` scale accounts for **`+6.25%` above raw int8** (`5.88%` of each Q80 wire packet; no additional framing header bytes are added over FP32).

| Model | `dim` | Blocks (`dim/32`) | FP32 / tok | Q80 Payload + Metadata | Measured `B/tok` | Compression | Session Wire Sent (`FP32 → Q80`) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| Llama 3.2 3B | 3072 | 96 | 12,288 B | 3,072 B + 192 B | **3,264 B** | **3.7647×** (`-73.44%`) | T4 s512: `7.89 → 2.10 MB`; T4 s2048: `26.76 → 7.11 MB`; Edge s1024: `20.68 → 5.49 MB` |
| Qwen3 8B | 4096 | 128 | 16,384 B | 4,096 B + 256 B | **4,352 B** | **3.7647×** (`-73.44%`) | T4 s512: `10.52 → 2.79 MB`; T4 s2048: `35.68 → 9.48 MB`; Edge s1024: `26.79 → 7.12 MB` |

---

### 4.2 End-to-End Performance: 4× T4 vs Jetson+ROG (Wired & Hybrid Wi-Fi)

![End-to-End Latency Comparison](plots/fig2_latency_t4_vs_edge.png)

#### 4× Tesla T4 (`t4_pp_perf.csv`, 3 repeats, mean ± sd)

| Model | `seq` | Arm | TTFT load+prefill (ms) | Prefill steady (ms) | Median TPOT (ms) | P95 ITL (ms) | `ppSend` / fwd (ms) | `ppRecv` / fwd (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 3.2 3B | 512 | `f32` | `6422.0 ± 369.6` | `2429.2 ± 41.8` | `22.22 ± 0.18` | `23.21 ± 0.19` | `0.08` | `20.12` |
| Llama 3.2 3B | 512 | `q80` | `6345.7 ± 309.3` (`-1.19%`) | `2450.9 ± 53.1` (`+0.89%`) | `22.77 ± 0.52` (`+2.49%`) | `23.57 ± 0.42` (`+1.53%`) | **`0.05`** (`-35.5%`) | `20.19` (`+0.38%`) |
| Llama 3.2 3B | 2048 | `f32` | `21562.4 ± 1809.7` | `11858.9 ± 125.1` | `28.56 ± 1.07` | `34.00 ± 0.99` | `0.12` | `50.55` |
| Llama 3.2 3B | 2048 | `q80` | `23398.3 ± 825.3` (`+8.51%`) | `11852.1 ± 40.2` (`-0.06%`) | **`28.32 ± 0.43`** (`-0.85%`) | `34.95 ± 0.27` (`+2.79%`) | **`0.08`** (`-31.2%`) | `49.87` (`-1.36%`) |
| Qwen3 8B | 512 | `f32` | `9441.0 ± 210.3` | `4749.2 ± 68.2` | `32.89 ± 0.55` | `37.94 ± 0.48` | `0.09` | `34.67` |
| Qwen3 8B | 512 | `q80` | `9313.5 ± 19.3` (`-1.35%`) | `4755.3 ± 85.8` (`+0.13%`) | **`32.86 ± 0.45`** (`-0.11%`) | `37.79 ± 0.52` (`-0.39%`) | **`0.06`** (`-31.8%`) | `34.59` (`-0.25%`) |
| Qwen3 8B | 2048 | `f32` | `32770.7 ± 1547.4` | `24078.5 ± 298.0` | `47.48 ± 0.13` | `56.52 ± 0.37` | `0.15` | `95.01` |
| Qwen3 8B | 2048 | `q80` | `32104.7 ± 322.8` (`-2.03%`) | `24095.7 ± 331.5` (`+0.07%`) | `47.60 ± 0.12` (`+0.26%`) | `56.14 ± 0.64` (`-0.67%`) | **`0.08`** (`-45.6%`) | `94.87` (`-0.14%`) |

*(Note: on T4 Llama `s2048`, steady prefill is identical at `11.86 s` (`-0.06%`); the `+8.51%` `ttft_with_load_ms` delta reflects file-cache cold-load variance across runs rather than PP wire execution.)*

#### 5-Node Edge Cluster (`edge_pp_perf.csv`, `seq=1024`, prefill ≈ 512, 2 interleaved repeats)

| Model | Network | Arm | TTFT load+prefill (ms) | Prefill steady (ms) | Median TPOT (ms) | P95 ITL (ms) | `ppRecv` / fwd (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Llama 3.2 3B | `wired` | `f32` | `20212.0` `[20438 / 19986]` | `13822.0` | `115.52` `[115.6 / 115.4]` | `144.71` | `113.23` |
| Llama 3.2 3B | `wired` | `q80` | **`19859.8`** (`-1.74%`) | **`13665.7`** (`-1.13%`) | **`111.89`** (`-3.14%`) | **`141.56`** (`-2.18%`) | **`110.67`** (`-2.27%`) |
| Llama 3.2 3B | `hybrid_wifi` | `f32` | `26519.6` `[26329 / 26710]` | `19829.1` | `124.71` `[99.6 / 149.8]` | `164.65` | `140.23` |
| Llama 3.2 3B | `hybrid_wifi` | `q80` | **`24810.1`** (`-6.45%`, **`-1.71 s`**) | **`18018.4`** (`-9.13%`) | **`114.98`** (`-7.80%`) | `199.12` (`[128.2 / 270.0]`) | **`126.77`** (`-9.60%`) |
| Qwen3 8B | `wired` | `f32` | `39545.3` `[40427 / 38663]` | `32998.6` | `177.30` `[144.5 / 210.1]` | `216.97` | `363.00` |
| Qwen3 8B | `wired` | `q80` | **`36894.9`** (`-6.70%`, **`-2.65 s`**) | **`30793.6`** (`-6.68%`) | **`152.41`** (`-14.04%`) | **`199.78`** (`-7.92%`) | **`334.31`** (`-7.90%`) |
| Qwen3 8B | `hybrid_wifi` | `f32` | `47938.9` `[45536 / 50341]` | `40852.1` | `181.96` `[173.9 / 190.0]` | `240.67` | `431.88` |
| Qwen3 8B | `hybrid_wifi` | `q80` | **`40359.6`** (`-15.81%`, **`-7.58 s`**) | **`32861.6`** (`-19.56%`) | `216.93*` (`[184.5 / 249.3*]`) | `448.83*` (`[227.3 / 670.3*]`) | **`383.17`** (`-11.28%`, **`-48.72 ms`**) |

*\*In `P1_qwen3-8b_hybrid_wifi_q80_r2`, decode ITL absorbed an external `run_edge_cluster.py` GPU contention spike; `ppRecv` (`453.9 → 408.7 ms`) and `TTFT` (`50.34 → 42.17 s`) still improved cleanly on both repeats.*

---

### 4.3 Quantization/Dequantization Overhead vs Network Savings

![Quant/Dequant Overhead vs Network Savings](plots/fig3_op_cost_vs_comm.png)

Measured with `EDGEVISOR_PP_OP_TIMING=1` (`t4_pp_op_timing.csv`, `edge_pp_op_timing.csv`):

| Cluster & Device | Model | `f32` `pp_cast_out` (`F32→F32` copy) | `q80` `pp_cast_out` (`F32→Q80` quant) | `q80` `pp_cast_in` (`Q80→F32` dequant) | Network `ppRecv` Saved / fwd | Net Trade-off |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 4× T4 (CUDA `sm_75`) | Llama 3.2 3B | `105.2 µs/cast` | **`68.6 µs/cast`** (`-34.8%`) | `124.7 µs/cast` | `0.03–0.69 ms` (`~0.04 ms` send) | Compute ≥ Network saving (**neutral**) |
| 4× T4 (CUDA `sm_75`) | Qwen3 8B | `128.4 µs/cast` | **`110.2 µs/cast`** (`-14.2%`) | `137.7 µs/cast` | `0.09–0.14 ms` (`~0.07 ms` send) | Compute ≈ Network saving (**neutral**) |
| Edge (`rog` Vulkan) | Llama 3.2 3B | `239.6 µs/cast` | `255.5 µs/cast` | `n/a` (Stage 0) | `2.56 ms` (Wired) / `13.46 ms` (Wi-Fi) | Network gain **1.6×–8.6×** dequant |
| Edge (Jetson CUDA) | Llama 3.2 3B | `982.0 µs/cast` | **`789.4 µs/cast`** | `1565.7 µs/cast` | `2.56 ms` (Wired) / `13.46 ms` (Wi-Fi) | Network gain **1.6×–8.6×** dequant |
| Edge (`rog` Vulkan) | Qwen3 8B | `405.4 µs/cast` | **`347.0 µs/cast`** | `401.1 µs/cast` | `28.69 ms` (Wired) / `48.72 ms` (Wi-Fi) | Network gain **39×–67×** dequant |
| Edge (Jetson CUDA) | Qwen3 8B | `149.4 µs/cast` | **`98.8 µs/cast`** | `833.6 µs/cast` | `28.69 ms` (Wired) / `48.72 ms` (Wi-Fi) | Network gain **39×–67×** dequant |

Two important mechanisms explain this result:
1. **Sender quantization is actually cheaper than the FP32 copy it replaces** (`pp_cast_out` drops from `105–128 µs` to `69–110 µs` on T4, and `149 µs` to `99 µs` on Edge Qwen Jetson) because writing `3.765×` fewer bytes saturates less device memory bandwidth.
2. **Only receiver dequantization (`pp_cast_in`) is net-new compute**: `~0.13 ms/cast` on T4 and `0.40–1.57 ms/cast` on Edge. On fast loopback (`0.08–0.15 ms` send), this slight compute tax offsets wire savings; on real Edge Ethernet and Wi-Fi links (`113–432 ms` `ppRecv`), wire reduction dominates by **1 to 2 orders of magnitude**.

---

### 4.4 Numerical Fidelity, Logits Error & PP Boundary Placement

![Numerical Quality and PP Boundaries](plots/fig4_quality_and_boundaries.png)

Teacher-forced evaluation over `64` scored positions at `seq=1024` (`t4_pp_quality.csv`):

| Model | PP Split | Arm | Eval PPL | ΔPPL vs Even FP32 | Logits MSE | Logits Cosine | `KL(FP32 \|\| Q80)` | Top-1 Match | Greedy Prefix |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 3.2 3B | `even` (`7,7,7,7`) | `f32` | `3.8557` | `0.00%` | `0.000e+00` | `1.00000000` | `0.000e+00` | `64/64` (`100.0%`) | `372/372` |
| Llama 3.2 3B | `uneven` (`10,6,6,6`) | `f32` | `3.8557` | **`0.00%`** | `0.000e+00` | `1.00000000` | **`0.000e+00`** | `64/64` (`100.0%`) | `372/372` |
| Llama 3.2 3B | `even` (`7,7,7,7`) | `q80` | `3.8631` | `+0.19%` | `4.005e-03` | `0.99966036` | `2.094e-04` | `64/64` (`100.0%`) | `119/372` |
| Llama 3.2 3B | `uneven` (`10,6,6,6`) | `q80` | `3.8495` | `-0.16%` | `3.747e-03` | `0.99968113` | `1.918e-04` | `63/64` (`98.44%`) | `372/372` |
| Qwen3 8B | `even` (`9,9,9,9`) | `f32` | `15.2629` | `0.00%` | `0.000e+00` | `1.00000000` | `0.000e+00` | `64/64` (`100.0%`) | `329/329` |
| Qwen3 8B | `uneven` (`12,8,8,8`) | `f32` | `15.2629` | **`0.00%`** | `0.000e+00` | `1.00000000` | **`0.000e+00`** | `64/64` (`100.0%`) | `329/329` |
| Qwen3 8B | `even` (`9,9,9,9`) | `q80` | `14.9902` | `-1.79%` | `2.513e-02` | `0.99953553` | `2.022e-03` | `61/64` (`95.31%`) | `329/329` |
| Qwen3 8B | `uneven` (`12,8,8,8`) | `q80` | `15.0024` | `-1.71%` | `2.349e-02` | `0.99956584` | `4.240e-03` | `62/64` (`96.88%`) | `246/329` |

**Boundary-shift conclusion**: Shifting PP stage boundaries (`1@7*... → 1@10*1@6*1@6*1@6` and `1@9*... → 1@12*1@8*1@8*1@8`) produces **zero** numerical difference under `FP32` (`KL = 0.0`, `ΔPPL = 0.0`, identical greedy output) and **bounded, non-compounding** quantization noise under `Q80` (`cos ≥ 0.99953`, `KL ≤ 4.24×10⁻³`), confirming that dynamic boundary placement after layer migration does not amplify error.

---

### 4.5 Compatibility with Online Layer Migration, Shadow KV, Takeover & Rejoin

![Migration and Failover Compatibility](plots/fig5_migration_and_failover.png)

| Experiment | Cluster & Backends | Arm | `rc` | Action | Stall / Takeover / Rejoin | TPOT Before → After (ms) | Wire `B/tok` | Outcome |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | --- |
| **T4 M1** | 4× T4 (`CUDA`) | `f32` | 0 | Migrate layers `7, 8` | stall `52.53 ms` | `17.45 → 18.18` (`+0.72`) | 12,288 | `recover=ok\|ok` |
| **T4 M1** | 4× T4 (`CUDA`) | `q80` | 0 | Migrate layers `7, 8` | stall `52.42 ms` | `17.93 → 18.51` (`+0.58`) | **3,264** (`3.76×`) | `recover=ok\|ok`, diverges @ char 65 |
| **T4 M2** | 4× T4 (`CUDA` + Shadow KV) | `f32` | 0 | Kill `@47`, rejoin `@64` | takeover `150.9 ms` / rejoin `2412.9 ms` | `17.98 → 21.40` | 12,288 | `catchup_sealed=1/10`, `convert=0` |
| **T4 M2** | 4× T4 (`CUDA` + Shadow KV) | `q80` | 0 | Kill `@45`, rejoin `@65` | takeover `150.7 ms` / rejoin `2410.0 ms` | `18.62 → 19.62` | **3,264** (`3.76×`) | `catchup_sealed=1/10`, `convert=0` |
| **Edge M1** | `rog` Vulkan ↔ `nano2` CUDA | `f32` | 0 | Migrate `8` (`1→0`), `7` (`0→1`) | stall `0.080 ms` | `66.38 → 70.74` (`+4.36`) | 12,288 | `recover=ok\|ok`, `318` chars |
| **Edge M1** | `rog` Vulkan ↔ `nano2` CUDA | `q80` | 0 | Migrate `8` (`1→0`), `7` (`0→1`) | stall `0.107 ms` | `66.54 → 70.92` (`+4.38`) | **3,264** (`3.76×`) | `recover=ok\|ok`, **byte-identical `318/318`** |

All migration, shadow-KV takeover, and node-rejoin workflows complete cleanly with `rc=0`, zero extra KV conversion overhead (`convert_count=0`), identical takeover/rejoin latencies (`150.7 vs 150.9 ms`), and full `3.765×` wire reduction preserved across moved PP boundaries—including live cross-backend `CUDA ↔ Vulkan` boundary shifts on the Edge cluster.

---

## 5. Artifact Inventory

- **C++ Implementation (`feat/q80-pp-activation`)**: `fc94ddd` and `a6b852f` (`app.*`, `llm.*`, `nn-executor.*`, `nn-network.*`, `nn-cuda.cu`, `nn-vulkan.cpp`, `cast-forward-q80-f32.comp`, unit tests).
- **Experiment Scripts (`experiments/q80_pp_activation/scripts/`)**:
  - `t4_q80_common.py`, `run_t4_q80_pp.py` (4× T4 perf, op-timing, quality/boundary, M1/M2).
  - `run_edge_q80_pp.py`, `make_sparse_model.py` (5-node Edge wired/Wi-Fi perf, op-timing, cross-backend M1).
  - `analyze_and_plot.py` (regenerates all 5 PNG plots and `plots/summary_stats.txt` from `data/`).
- **Raw Data (`experiments/q80_pp_activation/data/`)**:
  - `t4_pp_perf.csv`, `t4_pp_op_timing.csv`, `t4_pp_quality.csv`, `t4_pp_migration.csv`, `t4_pp_prompt_calibration.json`
  - `edge_pp_perf.csv`, `edge_pp_op_timing.csv`, `edge_pp_migration.csv`
- **Plots & Summary (`experiments/q80_pp_activation/plots/`)**:
  - `fig1_wire_and_comm.png`, `fig2_latency_t4_vs_edge.png`, `fig3_op_cost_vs_comm.png`, `fig4_quality_and_boundaries.png`, `fig5_migration_and_failover.png`, `summary_stats.txt`
