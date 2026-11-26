# Mixed-precision KV: 4x T4 and 5-node heterogeneous edge measurements

This report covers one question: if a pipeline keeps a redundant (shadow) copy of every boundary layer's KV so a neighbour can take over, what does it cost to put that copy — and optionally the primary KV — in Q2/Q4 instead of FP32, and what does it buy?

Everything below comes from real runs of the unmodified `EdgeVisor/edgevisor` binary. No number in this report was estimated, interpolated, or copied from a model. Each section names the CSV or JSON it reads, and `scripts/analyze_and_plot.py` re-derives every figure and the whole of `plots/summary_stats.txt` from those same files. The only quoted-not-measured figures are the four numbers from the `c79fceb` commit message, and they are labelled as such wherever they appear.

Groups, as `scripts/t4_common.py` and `scripts/run_edge_cluster.py` define them:

| Group | Primary KV | Shadow KV | Meaning |
| --- | --- | --- | --- |
| G0 | F32 | F32 | baseline; both copies exact |
| G1 | F32 | Q2 | exact primary, cheap redundant copy |
| G2 | Q4 | F32 | cheap primary, exact redundant copy |
| G3 | Q4 | Q2 | both copies quantized |

`q4` is only legal for the primary and `q2` only for the shadow (`parseKvFloatTypeValue` enforces it), so these four are the entire legal space.

---

## 1. Core results

### 1.1 Headline numbers

| Dimension | G0 F32/F32 | G1 F32/Q2 | G2 Q4/F32 | G3 Q4/Q2 | Source |
| --- | --- | --- | --- | --- | --- |
| Total KV, 4xT4 s4096 d2, 4 nodes | 1342.2 MB (1.000) | 978.8 MB (0.729) | 553.1 MB (0.412) | 189.8 MB (0.141) | `t4_memory_matrix.csv` |
| Total KV, edge s16384 d2, 5 nodes | 5632 MB (1.000) | — | — | 757.5 MB (0.134) | `edge_memory_probe.csv` |
| Redundant shadow only, 4xT4 s4096 d2 | 402.7 MB (1.000) | 39.3 MB (0.098) | 402.7 MB (1.000) | 39.3 MB (0.098) | `t4_memory_matrix.csv` |
| Extra redundant layers out of the same budget | — | 0..+9 | 0 | 0..+9 | `t4_max_shadow_depth.csv` |
| TTFT prefill vs G0 | — | -1.1%..+0.4% | +0.7%..+2.9% | +0.1%..+2.0% | `t4_perf_summary.csv` |
| TPOT vs G0 | — | -3.7%..+4.1% | +26.7%..+143.8% | +27.2%..+134.8% | `t4_perf_summary.csv` |
| PPL vs G0 | 0 | **0.0000% (bit-exact)** | +0.96%..+4.56% | +0.96%..+4.56% | `t4_quality_matrix.csv` |
| Top-1 token agreement | 100% | **100%** | 93.75%..98.44% | 93.75%..98.44% | `t4_quality_matrix.csv` |
| shadow_ready_rate | 1.0000 | 1.0000 | 1.0000 | 1.0000 | `t4_op_timing*.csv`, `edge_op_timing.csv` |
| KV conversion, M1 Algo2 migration | 0 us | 1.28-3.36 ms | 1.58-3.80 ms | 1.39-2.30 ms | `t4_migration_takeover.csv` |
| KV conversion, M2 real dropout | 0 us | 24.29 ms | 11.68 ms | 1.00 ms | `t4_migration_takeover.csv` |

### 1.2 What each group is actually good for

**G1 (F32/Q2) is the latency-safe choice.** It is not merely "approximately free": its static quality metrics are *identical* to G0 to the last printed digit. PPL delta is exactly 0.0000 at all six cells, logits MSE exactly 0, cosine exactly 1.00000000, KL exactly 0, Top-1 agreement 64/64, and the generated text is byte-identical (`text_exact_match = 1`, prefix agreement equals the full length in all six cells). That is not a coincidence: with an FP32 primary the forward pass reads the exact KV, and Q2 exists only in the redundant copy that nobody reads unless a node dies. Its TPOT delta stays within one repeat-sigma of G0 in 9 of 10 cells (-3.73%..+4.07%), so the honest statement is "no measurable decode cost", not "zero cost".

**G2 and G3 buy 6.1x-6.2x on the primary copy and pay for it in decode.** The whole cost is concentrated in Decode, not in Prefill: TTFT moves by at most +2.9%, while TPOT at seq=4096 goes from 56.14 ms to 131.8-136.9 ms on Llama and from 79.07 ms to 163.8-166.0 ms on Qwen. G3 sits within -3.7%..+5.6% of G2 on TPOT while its accuracy is bit-for-bit the same as G2's: G2 and G3 share identical PPL, MSE, cosine, KL and Top-1 in every cell, as expected when the primary KV is Q4 in both and the shadow is never read on the happy path.

**G3 is the memory-extreme choice, and on this cluster it is the difference between a 32k window and a crash.** At seq=32768 depth=2 the F32 path allocated its 2560 MB of KV and then died with `cudaMallocHost(&hostPointer, size) failed: out of memory (2)` on nano2 with 737.4 MB still available; G3 held the same layout in 369.3 MB with 2817.0 MB free (`edge_memory_probe.csv`, rows `E1P_G0_s32768_d2` and `E1P_G3_s32768_d2`). G3 did not *complete* that run either — it stopped with `PP peer offline without ready shadow cache` — and that failure is reported as-is in §5.4 rather than smoothed over.

**Both quantized groups convert in about a millisecond, and the conversion is not what makes a takeover slow.** In the 12 M1 migration runs G1/G2/G3 convert in 1.28-3.80 ms against a 200.4-202.0 ms switch stall, i.e. 0.64%-1.89% (G0 converts nothing and stalls the same ~200 ms). In the four M2 real-dropout runs it is 1.00-24.29 ms against a 458.2-552.5 ms gap, i.e. 0.18%-5.30%. On the edge, E3 G3 converts 5 times for 3121 us inside a 1036.5 ms takeover stall, i.e. 0.30%. The pause is dominated by the weight reload, the pipeline relink and the catch-up, not by KV repacking.

### 1.3 The cost curve in one line

The cost of Q4 primary is a Decode-time term that scales with context, not a fixed tax: at seq=512 it is +26.7%..+37.9% TPOT, at 2048 it is +63%..+119%, at 4096 it is +107%..+144%. The benefit is a memory term that also scales with context, and it is largest exactly where the cost is largest — which is why the choice is genuinely a trade and not a free win.

---

## 2. Environments and configurations

### 2.1 4x Tesla T4 (CUDA)

| Item | Value |
| --- | --- |
| Host | `cloud25`, 48 hardware threads |
| GPUs | 4x Tesla T4, 15360 MiB each, driver 595.99.02, CUDA 13.2 runtime |
| Build | `EdgeVisor/edgevisor`, `-arch sm_75`, single binary for all four groups |
| Model A | Llama 3.2 3B Instruct Q40, `1@7*1@7*1@7*1@7` (28 layers, 4 stages) |
| Model B | Qwen3 8B Q40, `1@9*1@9*1@9*1@9` (36 layers, 4 stages) |
| Backend | `--backend cuda --nthreads 1 --buffer-float-type q80` |
| Sampling | `--temperature 0 --seed 42 --last-stage-sampling 0 --benchmark` |
| Shadow depth | pinned only through `EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS` |
| Budget signalling | `EDGEVISOR_FREE_BYTES_OVERRIDE` (not `--memory-limit-gib`: an RLIMIT_AS trips CUDA's virtual reservations immediately) |

`--last-stage-sampling 0` and `--benchmark` are mandatory for the quality matrix; `run_t4_quality.py` documents both as prerequisites discovered by measurement, not preference. The perf and op-timing families are kept strictly apart: op timing needs a device sync per KV op, so those runs never feed the TPOT/ITL numbers.

Three measurement families, three files, never mixed:

| Family | File | Shape |
| --- | --- | --- |
| Memory matrix | `t4_memory_matrix.csv` | 288 rows = 2 models x 4 groups x 3 seqs x 3 depths x 4 nodes, all `status=ok` |
| Depth ramp | `t4_max_shadow_depth_ramp.csv` -> `t4_max_shadow_depth.csv` | 408 launched steps, summarised into 96 budget rows |
| Perf | `t4_perf_summary.csv` | 40 cells, 3 repeats each, all `ok_repeats=3` |
| Op timing | `t4_op_timing_summary.csv` / `t4_op_timing.csv` | 24 cells / 96 node rows, all rc=0 |

### 2.2 Five-node heterogeneous edge (Vulkan + CUDA)

| Stage | Node | Hardware | Memory | Backend |
| --- | --- | --- | --- | --- |
| 0 (root) | `rog` | RTX 3060 Laptop | 6144 MiB VRAM | Vulkan, `--gpu-index 1` |
| 1 | `nano2` | Jetson Orin | 7.6 GiB | CUDA |
| 2 | `nx1` | Jetson Orin | 15.3 GiB | CUDA |
| 3 | `nano1` | Jetson Orin | 7.6 GiB | CUDA |
| 4 | `nx2` | Jetson Orin | 15.3 GiB | CUDA |

- Model: Llama 3.2 3B Q40, ratios `1@8*1@6*1@4*1@5*1@5` (28 layers over 5 stages).
- JetPack: R36 rev 4.7 (L4T, aarch64).
- **Worker thread mode `auto-shadow-kv-1`.** The launcher requests 4 threads and passes no flag, because this build rejects an explicit `--nthreads` other than 1 while shadow KV is on (`app.cpp` throws "Shadow KV requires --nthreads 1", `nn-executor.cpp` throws "Shadow KV requires one executor thread"). The worker sizes itself from `hardware_concurrency` at parse time and then re-applies the default after bootstrap, landing on 1. The observed count is read back from each worker log (`backend=cuda threads=N`) and stamped into the CSV: `worker_threads = nano1:6|nano2:6|nx1:8|nx2:8` is the *hardware* thread count the worker printed at device selection, not the executor count. This is recorded rather than assumed so no table claims a thread budget the run never had.
- **E3's `depth=3` is a hard constraint, not a tuning choice.** With these ratios the dead stage 3 owns layers [18,23), five wide. At depth 2, nx1 holds [18,19] and nx2 holds [21,22], so layer 20 has no owner and the engine stops with `partial-cover` instead of splitting. Depth 3 is the only depth at which the two neighbours' covers meet and this topology can take the stage over at all (`run_edge_cluster.py`, `E3_DEPTH`).

---

## 3. Memory and redundant depth

**Files:** `t4_memory_matrix.csv`, `t4_max_shadow_depth.csv`, `t4_max_shadow_depth_ramp.csv`, `edge_memory_depth.csv`, `edge_memory_probe.csv`. **Figure:** `plots/fig1_memory_compression.png`, `plots/fig2_shadow_depth_budget.png`.

### 3.1 Total KV, and how the two halves move independently

Each group changes exactly one half of the pair, so the matrix separates the two effects cleanly. At Llama s4096 d2 (four nodes summed, from the per-node `[kv-memory]` lines):

| Group | Primary | Shadow | Total | Total/FP32 |
| --- | --- | --- | --- | --- |
| G0 | 939.5 MB | 402.7 MB | 1342.2 MB | 1.000 |
| G1 | 939.5 MB | 39.3 MB | 978.8 MB | 0.729 |
| G2 | 150.5 MB | 402.7 MB | 553.1 MB | 0.412 |
| G3 | 150.5 MB | 39.3 MB | 189.8 MB | 0.141 |

The primary shrinks by 6.24x (939.5 -> 150.5 MB) when it goes to Q4 and the shadow by 10.24x (402.7 -> 39.3 MB) when it goes to Q2; at s2048 both factors are 6.10x and 9.85x, so the codec's ratio is stable and the absolute saving is what scales with context. The residual above that product is the per-block metadata and residual stream, which does not compress: 3.67 MB of meta for G2/G3 at Llama s2048 versus 0 for G0, and 5.25 MB for G3 versus 1.57 MB for G1 (`meta_and_residual_bytes`, `t4_memory_matrix.csv`). Note that Q2 is *relatively* the better deal in bytes-per-quality because the shadow is a stand-by copy, not the copy the forward pass reads; the same 2-bit format on the primary would be unusable, and the code does not allow it.

Across the whole matrix the ratios are stable, not cherry-picked: over the 18 measured cells per group G3 lands at 0.131-0.179 of the FP32 total, G2 at 0.280-0.563, G1 at 0.584-0.875.

### 3.2 Why the resident footprint barely moves at 4x T4

The KV numbers above are large in relative terms and small in absolute terms next to the weights. At Llama the model file is 3.38 GB, so each of the four stages carries ~0.85 GB of weights regardless of group. That is why the root card's peak VRAM falls by only 26-146 MiB across G0->G3 at seq 512/2048 (e.g. 1279 -> 1163 MiB at s2048 d2), while the KV buffers themselves fall by 573 MB. The saving is real but it is a fraction of a card that also holds weights and activations.

At Llama seq=4096 the peak column breaks that monotonicity and the table must not be read as "G3 uses more memory". Six of the nine G1/G2/G3 cells at that sequence sit at 2311-2649 MiB on the root while all three G0 cells stay at 1373-1655 MiB; the three exceptions are G1 d2 at 1411 MiB and, at 2048, Qwen G1 d1/d2/d4 at 2877/3461/3705 MiB against G0's 3273/3409/3681. Qwen at 4096 is cleanly monotone in all three depths (3531/3503/3315/3287, 3683/3627/3467/3411, 3987/3875/3771/3659). A one-off host staging cost on the 4096-token prompt that lands on some runs and not others fits the pattern; the KV allocation itself, which is what `[kv-memory]` reports and what this experiment varies, moves in the expected direction in every one of the 36 cells. `peak_vram_mib` is therefore quoted here as a whole-process observation, not as a KV measurement.

### 3.3 The same spare bytes buy more redundant layers

`shadow-cap-mixed` asks each node for its free bytes and prices a shadow layer at the run's real shadow type. `shadow-cap` prices the same layer at FP32. The difference is the whole point of the feature, and `ba12972` fixed it: before that commit the comparison column derived the FP32 number by subtracting the resident primary cap, which let a Q4 primary inflate the FP32 figure and hide the gain. It now prices the FP32 shadow against the *same* primary, which is the only honest comparison.

Planner caps per stage, at the tightest budget measured for each model (`t4_max_shadow_depth.csv`):

| Model | seq | Budget | G1 FP32 shadow | G1 Q2 shadow | G3 FP32 shadow | G3 Q2 shadow |
| --- | --- | --- | --- | --- | --- | --- |
| Llama | 512 | 2.0 GiB | 16 | 17 | 17 | 18 |
| Llama | 2048 | 2.0 GiB | 12 | 15 | 13 | 17 |
| Llama | 4096 | 2.0 GiB | 8 | 13 | 10 | 16 |
| Llama | 4096 | 3.0 GiB | 17 | 26 | 19 | 28 |
| Qwen | 512 | 3.5 GiB | 13 | 13 | 13 | 14 |
| Qwen | 2048 | 3.5 GiB | 10 | 12 | 11 | 13 |
| Qwen | 4096 | 3.5 GiB | 8 | 11 | 10 | 13 |
| Qwen | 4096 | 6.0 GiB | 21 | 27 | 23 | 30 |

The gain is 0-9 layers per side, and it is largest where the budget is tightest: 9 at Llama s4096/3.0 GiB for both G1 and G3 (17 -> 26 and 19 -> 28), 7 at Qwen s4096/6.0 GiB for G3 (23 -> 30), and 0 where the FP32 shadow already reaches the geometry ceiling (Llama s512 at 3.0 and 4.0 GiB, Llama s2048 at 4.0 GiB, Qwen s512 at 4.5 and 8.0 GiB, Qwen s2048 at 8.0 GiB). It grows with context and with model size — precisely the two directions in which a fixed per-card budget binds first. At Llama s4096/2.0 GiB the Q2 shadow buys 5 extra layers over an FP32 shadow on the same primary (8 -> 13 for G1, 10 -> 16 for G3), i.e. it roughly doubles the depth the budget can hold.

### 3.4 The measured ceiling is geometry, not money

The depth ramp launched a real run at every depth from 1 upward and stopped when either a launch failed or the measured shadow bytes stopped growing. Every single one of the 96 budget rows reports `binding_constraint = stage-geometry` and `memory_binds = False`. On this hardware none of the four budgets is ever spent: the allocator runs out of *layers to copy* before it runs out of bytes. Llama's 4-stage 28-layer pipeline can hand out 14 copies per side; Qwen's 36-layer pipeline, 18. The `max_depth_ok` values are exactly 14 and 18 in every cell, at every budget, in every group.

The planner does not know that ceiling and this is visible in the table: it reports `shadow_mem_cap` as high as 28 for Llama and 36 for Qwen at the loose budgets, i.e. above what the allocator will actually accept (33 of 48 Llama rows and 24 of 48 Qwen rows price a cap the geometry cannot install). The report uses `max_depth_ok` — the measured ramp — for every depth claim, and quotes the planner numbers only as the *relative* comparison they are good for (Q2 shadow vs FP32 shadow at the same primary, §3.3). The two must not be confused: the planner says how many layers the bytes could pay for, the ramp says how many the pipeline can actually place.

This flips the usual framing and is worth stating plainly: at 4x T4 the mixed-precision budget buys **depth headroom that the geometry cannot currently spend**, not a larger achieved depth. What it does buy unconditionally is the byte cost of each of those copies, which is what the ladder in fig. 2(b)/(c) shows: at Llama s4096 d14 the FP32 shadow is 704.6 MB and the Q2 shadow is 68.8 MB. On a card where 704.6 MB is not spare, that difference is the difference between depth 14 and depth 8, which is exactly what the planner caps in §3.3 report.

### 3.5 The edge is where the budget actually binds

The 5-node ladder (`edge_memory_depth.csv`) moves in the same direction, but the pipeline total and the root's own number tell different stories. The per-node `compression_ratio` printed by the root is 0.900 (G1 s2048 d1) down to 0.139 (G3 s4096 d4); the *pipeline total* `kv_total_mb_all_nodes`, which sums all five nodes, is 0.800 down to 0.127 because the two 7.6 GiB nodes hold less KV than the 15.3 GiB ones and therefore save less in absolute bytes. Quoting `kv_total_mb_all_nodes` against the G0 total of the same cell gives, at s4096 d2: 1408.0 / 946.0 / 655.5 / 193.5 MB for G0..G3, i.e. G3 at 0.137. Over the six ladder cells the pipeline ratios are G1 0.519-0.800, G2 0.347-0.610, G3 0.127-0.150.

The interesting part is what happens at extreme context (`edge_memory_probe.csv`):

| Layout | G0 total KV | G0 nano2 free | G0 rog VRAM | G3 total KV | G3 nano2 free | G3 rog VRAM | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4096 d4 | 1920.0 MB | 2924.2 MB | 1653 MB | 243.5 MB (0.127) | 3311.8 MB | 1323 MB | both ok |
| 8192 d8 | 5696.0 MB | 1689.2 MB | 2632 MB | 657.1 MB (0.115) | 3034.1 MB | 1757 MB | both ok |
| 16384 d2 | 5632.0 MB | 2221.7 MB | 2686 MB | 757.5 MB (0.134) | 3418.3 MB | 1593 MB | both ok |
| 32768 d2 | 2560.0 MB | **737.4 MB** | 4319 MB | 369.3 MB (0.144) | 2817.0 MB | 2129 MB | **G0 oom, G3 error** |

Note on the last column of the probe table: `compression_ratio` in `edge_memory_probe.csv` is the root node's own ratio (the 5-stage `[kv-memory]` accounting), whereas `kv_total_mb_all_nodes` is the pipeline sum. Comparing the G3 pipeline total to the G0 pipeline total of the same cell gives 0.127 at 4096:4, 0.135 at 8192:2, 0.125 at 8192:4, 0.115 at 8192:8, 0.134 at 16384:2 and 0.144 at 32768:2 — the same story as the root ratio, slightly different by cell.

The 16384:2 row is the one to quote for capability: 5632.0 MB -> 757.5 MB, a 7.4x reduction on a cluster whose two smallest nodes have 7.6 GiB each, and that pairing completed. The 32768:2 row is the one to quote for the limit, and it needs care.

**G0 at 32768 did not run out of KV bytes; it ran out of pinned host memory.** Its five-node KV layout came to 2560.0 MB in total — well inside what a 7.6 GiB node can hold — and the failure the engine reported is `cudaMallocHost(&hostPointer, size) failed: out of memory (2)` on nano2 with 737.4 MB of `MemAvailable` still showing. That is a pinned-allocation failure under a large registration, not a plain "the node is full" condition, and the CSV carries the exact string so it is not rounded into one. So the correct claim is "the F32 layout at 32k could not be allocated on this node", not "32k needs more than 7.6 GiB".

**G3 at 32768 did not complete either.** It allocated 369.3 MB, kept 2817.0 MB free, and then stopped with `Critical error: inference stopped: PP peer offline without ready shadow cache`. That is the failover path refusing to promote a shadow copy it cannot vouch for — the safety property working as designed, on a layout where the peer relationship could not be established in the short-prompt probe. It is *not* evidence that Q4/Q2 supports 32k end to end. It is evidence that the 32k allocation problem that kills F32 does not arise under G3; end-to-end 32k service remains unproven on this cluster.

Two other probe rows are recorded as failures and are not hidden: `E1P_G0_s2048_d8` ended `error, rc=255` on the full prompt (1985 steps), and the 32k rows used a ~30-token short prompt with `--max-seq-len` at the full window, because the KV is statically sized from the window and a filled 32k prefill costs ~40 minutes while changing nothing about the allocation. `planner_note` records which prompt each row used so no short-prefill row can be mistaken for a full one.

---

## 4. Latency and operator cost

**Files:** `t4_perf_summary.csv`, `t4_op_timing_summary.csv`, `t4_op_timing.csv`, `edge_perf_summary.csv`, `edge_op_timing.csv`. **Figures:** `plots/fig3_latency_ttft_tpot_itl.png`, `plots/fig4_op_breakdown_and_readiness.png`.

### 4.1 Prefill is precision-blind, Decode is not

TTFT is a Prefill measurement and it does not see the change. Across all 30 4xT4 cells the prefill TTFT of G1/G2/G3 stays within -1.07%..+2.90% of G0 (G1 -1.07%..+0.43%, G2 +0.71%..+2.90%, G3 +0.05%..+1.97%). That is expected: Prefill writes the cache once and reads it in bulk, so the arithmetic format barely matters; Q4/Q2 changes the cost of *reading the whole cache per token*, which is what Decode does.

TPOT tells the real story, and the shape is the point:

| Model | seq | depth | G0 | G1 | G2 | G3 |
| --- | --- | --- | --- | --- | --- | --- |
| Llama | 512 | 2 | 20.30 ms | 19.81 ms (-2.4%) | 27.98 ms (+37.9%) | 27.75 ms (+36.7%) |
| Llama | 2048 | 2 | 33.84 ms | 34.42 ms (+1.7%) | 68.81 ms (+103%) | 70.29 ms (+108%) |
| Llama | 4096 | 2 | 56.14 ms | 57.13 ms (+1.8%) | 136.87 ms (+144%) | 131.82 ms (+135%) |
| Qwen | 512 | 2 | 33.31 ms | 33.39 ms (+0.3%) | 42.21 ms (+26.7%) | 42.37 ms (+27.2%) |
| Qwen | 2048 | 2 | 54.32 ms | 52.88 ms (-2.7%) | 92.06 ms (+69.5%) | 88.66 ms (+63.2%) |
| Qwen | 4096 | 2 | 79.07 ms | 79.20 ms (+0.2%) | 165.96 ms (+109.9%) | 163.75 ms (+107.1%) |

G1's deviation is inside the run-to-run spread: of its 10 cells, 9 are within one sigma of the G0 repeat distribution (and the tenth, Llama 2048 d1 at +4.07%, is +1.37 ms against a combined sigma of 1.14 ms). The one cell where G1 is faster than G0 by more than noise, Qwen 2048 d1 at -3.73%, is a reminder that a -2 ms move on a 54 ms token is measurement variation, not an advantage. The honest claim is: **G1 has no measurable decode cost.**

G2/G3 are outside the spread in all 20 cells, by 26.7% at best and 143.8% at worst, and the magnitude scales with the KV the attention has to read. That is the dequantization-and-attention term, not a fixed overhead.

### 4.2 Where the extra time goes

The `[kv-perf]` counters (4xT4, pipeline sum over four nodes) split the KV work:

| Cell | kv_shift_primary | kv_shift_shadow | kv_att | shadow_compute | window | att/attempt | shadow/attempt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Llama s4096 G0 | 212.4 ms | 104.9 ms | 53303.2 ms | 19294.9 ms | 72915.5 ms | 83.3 ms | 30.1 ms |
| Llama s4096 G1 | 170.1 ms | 720.8 ms | 53729.3 ms | 19894.3 ms | 74514.5 ms | 84.0 ms | 31.1 ms |
| Llama s4096 G2 | 859.7 ms | 101.5 ms | 57947.8 ms | 19683.2 ms | 78592.2 ms | 90.5 ms | 30.8 ms |
| Llama s4096 G3 | 824.6 ms | 693.1 ms | 57151.9 ms | 20212.4 ms | 78882.0 ms | 89.3 ms | 31.6 ms |

The counters are not additive — `shadow_compute` is the whole shadow pass and `kv_att`/`kv_shift_*` overlap it by construction — so read them as three separate answers:

1. **`kv_shift_primary` grows 3.9x-4.1x when the primary goes Q4** (212 -> 860 ms at Llama s4096, 284 -> 1135 ms at Qwen s4096; 2.4x-4.1x across all six cells). Shifting a quantized window means moving and repacking block-coded data; it is linear in context and it is small in absolute terms (1.14 s against a 121 s KV window at Qwen s4096).
2. **`kv_shift_shadow` grows 5.4x-6.9x at s2048/4096 when the shadow goes Q2** (105 -> 721 ms Llama, 111 -> 618 ms Qwen) and only 2.3x-3.5x at s512, where the absolute numbers are tens of milliseconds. Interesting, and not the naive expectation: the *shadow* Q2 shift is more expensive than an FP32 shadow shift. The Q2 window has to be repacked into block groups per token step, while F32 needs only a memmove.
3. **`kv_att` grows least at long context and most at short** — +7.2%/+9.5%/+35.3% for Llama and +2.8%/+6.0%/+14.3% for Qwen at 4096/2048/512 — and `shadow_compute_per_attempted` moves by only -0.9%..+15.7%, i.e. essentially not at all. The shadow pass is layer compute (weights, FFN, norms) and its cost is set by how many layers are redundant, not by the KV format.

So the +135% TPOT is *not* explained by the KV shift (under 2% of the window) nor by shadow work (unchanged). It is the dequantization inside attention: every decode token reads the entire quantized window and decodes it, so the absolute cost grows with context exactly as TPOT does. The relative `kv_att` growth is *smallest* at long context precisely because the shadow pass, which the counter includes and which does not care about KV format, grows with the window too and dilutes it. The instrumented sweep also forces a device sync per KV op, so its `kv_att` is a different mix from free-running decode and understates the dequantization term. Read the TPOT table in §4.1 as the primary evidence and these counters as the explanation of *where* the work moved, not as a budget that adds up.

### 4.3 What `c79fceb` changed

Quoting the commit message, not a re-measurement: the original Q4/Q2 attention pair was structured per 32-token group, forcing a `cudaBlockReduceSum` over channel threads for every output token — 32 block reductions (64 `__syncthreads()` fences) per sealed group in the score pass, plus a block reduction per residual-tail token. `c79fceb` restructured both kernels to the shape the F32 multihead kernel already uses (one thread per key position, no cross-thread reduction, warp-uniform code-word addresses, a 128-entry shared attention tile). Its message records the effect on the 4xT4 Llama G3 smoke as decode 29.28 -> 34.16 tok/s, TPOT 34.17 -> 29.31 ms, root `kv_att_us` 400809 -> 337541, with accuracy unchanged (the PR13/PR14 oracles identical to the last printed digit, `nn-cuda-test` 291/291).

Every G2/G3 number in this report was taken **after** that commit, so the cost curve in §4.1 is the post-optimization curve. The commit's own before/after pair is the only evidence here for what the optimization was worth, and it is labelled as a commit quote in fig. 4(a) for that reason.

### 4.4 shadow_ready_rate = 1.0000 everywhere

| Set | Node-rows | Attempted | Completed | Rate |
| --- | --- | --- | --- | --- |
| 4xT4, per group | 24 each | 2236 each | 2236 each | 1.0000 |
| 4xT4, total | 96 | 8944 | 8944 | 1.0000 |
| Edge, per group | 5 each | 115 each | 115 each | 1.0000 |
| Edge, total | 20 | 460 | 460 | 1.0000 |

This is the property the whole design rests on: a shadow copy that is not filled at the moment of a takeover is worthless, and the failover path refuses to promote one (`PP peer offline without ready shadow cache`, the exact string that stopped the G3 32k probe). At 9404 attempts across two clusters and two backends, zero were left incomplete. The counter is only incremented when shadow KV is actually enabled for the executor (`nn-executor.cpp`, `resetBubbleShadowStateForForward`), so a run with the feature off reports no attempts rather than a fake 100%.

One caveat on the edge column: the `rog` root runs Vulkan and does not implement the per-op KV timing sink, so its `kv_att_us`/`kv_shift_*` are near-zero and its `shadow_compute` is 0 by construction, not by performance. Its *readiness* counters are still valid, because readiness is counted in the executor, not the backend. The edge `kv_shift`/`kv_att` numbers used anywhere in this report are therefore sums over the four Jetson stages only.

Edge `[kv-perf]`, seq=512 depth=2, four Jetsons summed:

| Group | shift_primary | shift_shadow | kv_att | shadow_compute | window |
| --- | --- | --- | --- | --- | --- |
| G0 | 43.4 ms | 37.3 ms | 2051.6 ms | 3241.3 ms | 2132.3 ms |
| G1 | 40.8 ms | 121.8 ms | 2333.6 ms | 3607.2 ms | 2496.2 ms |
| G2 | 141.6 ms | 42.0 ms | 3162.3 ms | 3242.7 ms | 3345.8 ms |
| G3 | 126.8 ms | 106.5 ms | 3427.9 ms | 3616.8 ms | 3661.2 ms |

The same two effects appear at edge scale (seq=512, so the absolute numbers are much smaller): Q4 primary multiplies the primary shift by 2.9x-3.3x, Q2 shadow multiplies the shadow shift by 2.9x-3.3x, `kv_att` grows 1.14x-1.67x, and `shadow_compute` moves 1.00x-1.12x. Edge TPOT at this size goes 95.20 -> 88.78 -> 178.15 -> 151.25 ms for G0..G3 (`edge_perf_summary.csv`), i.e. G1 is 6.7% *faster* than G0 and G2/G3 are +87%/+59%. On a memory-bandwidth-starved Jetson a 2-bit shadow cuts real traffic, so G1 can gain rather than lose; that is recorded as measured, with the caveat that `edge_perf_summary.csv` holds one repeat per group, so the G1 gain needs re-measurement before it is quoted as a speedup.

---

## 5. Quality, migration and failover

**Files:** `t4_quality_matrix.csv`, `t4_migration_takeover.csv`, `t4_rejoin_summary.json`, `edge_failover.csv`. **Figure:** `plots/fig5_quality_and_migration.png`.

### 5.1 Static quality: G1 is exact, G2/G3 are a bounded approximation

Teacher-forced evaluation, 64 scored positions per cell, on a long technical corpus (`quality_corpus.txt`), with FP32 logits from the G0 run as the reference (`t4_quality_matrix.csv`):

| Model | seq | G1 dPPL | G2/G3 dPPL | G2/G3 logits MSE | G2/G3 cosine | G2/G3 KL | G2/G3 Top-1 | G1 Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama | 512 | 0.0000% | +4.5577% | 0.037779 | 0.997304 | 0.011437 | 95.31% | 100% |
| Llama | 2048 | 0.0000% | +0.9630% | 0.027455 | 0.997893 | 0.011714 | 98.44% | 100% |
| Llama | 4096 | 0.0000% | +4.4220% | 0.034653 | 0.997177 | 0.020064 | 98.44% | 100% |
| Qwen | 512 | 0.0000% | +3.9101% | 0.051897 | 0.997820 | 0.013284 | 95.31% | 100% |
| Qwen | 2048 | 0.0000% | +2.9919% | 0.041760 | 0.998301 | 0.014482 | 95.31% | 100% |
| Qwen | 4096 | 0.0000% | +2.4120% | 0.047708 | 0.997874 | 0.010823 | 93.75% | 100% |

**G1 is bit-exact, not approximately equal.** PPL delta 0.000000 in all six cells, logits MSE exactly 0.0, MAE exactly 0.0, max-abs exactly 0.0, cosine exactly 1.00000000, KL exactly 0.0, Top-1 64/64, and greedy text byte-identical to G0 (`text_exact_match=1`, prefix agreement = full length). This is the expected result — the FP32 primary is what the forward pass reads — and it is verified rather than assumed.

**G2 = G3 to the last printed digit.** Every scalar in those two rows is identical in all six cells. That follows from the same reasoning: the primary KV is Q4 in both and the shadow is never read on the happy path, so the shadow's format cannot affect the logits. It also means these numbers measure **Q4-primary quality**, not Q2.

**Q4/Q2 is a lossy approximation and the report says so.** PPL is up 0.96%-4.56%, Top-1 agreement is 93.75%-98.44% (so 1-4 of 64 next-token argmaxes differ), and greedy text diverges from G0 at 9-294 characters in, out of a 159-705 character continuation. The distributions stay close — cosine 0.9972-0.9983, KL 0.011-0.020 nats, MAE 0.123-0.155, max-abs 2.25-3.17 — which is why the text remains semantically coherent rather than degenerating, but it is not the same text. The PPL penalty is not monotone in context (Llama is worst at 512 and 4096, best at 2048), so it should be read as a ~1-5% band, not a trend. The shortest prefix agreement, Llama 512 at 9 characters, is the worst cell in the whole matrix and is worth quoting as such rather than hiding behind the range.

### 5.2 M1: Algo2 migration with a cross-precision redundant copy

Three repeats per group. A pipeline is built with redundant boundary copies, then a `set_pp_migration` command is issued through the root's plan UDS at a decode position. Moving a layer onto a new stage is the moment the target promotes its redundant copy to the primary precision, which is where `[kv-takeover-convert]` runs (`t4_migration_takeover.csv`, rows `M1_*`).

| Group | Migration layers | Convert kinds | Convert total | Convert max | Switch stall | Convert share | TPOT before -> after | Rollback |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 r1 | 7\|8 | Q2->F32 | 3356 us | 1819 us | 200.98 ms | 1.67% | 22.06 -> 25.44 ms | 0 |
| G2 r1 | 7\|8 | F32->Q4 | 3800 us | 2222 us | 201.28 ms | 1.89% | 25.32 -> 24.53 ms | 0 |
| G3 r1 | 7\|8 | Q2->Q4 | 2303 us | 1167 us | 200.56 ms | 1.15% | 26.28 -> 26.12 ms | 0 |
| G1 r2 | 7 | Q2->F32 | 1486 us | 1486 us | 201.17 ms | 0.74% | 24.11 -> 25.07 ms | 0 |
| G2 r2 | 7 | F32->Q4 | 1577 us | 1577 us | 200.50 ms | 0.79% | 25.46 -> 27.54 ms | 0 |
| G3 r2 | 7 | Q2->Q4 | 1410 us | 1410 us | 200.36 ms | 0.70% | 27.31 -> 28.96 ms | 0 |
| G1 r3 | 7 | Q2->F32 | 1280 us | 1280 us | 200.91 ms | 0.64% | 22.52 -> 23.86 ms | 0 |
| G2 r3 | 7 | F32->Q4 | 2359 us | 2359 us | 201.98 ms | 1.17% | 24.90 -> 27.44 ms | 0 |
| G3 r3 | 7 | Q2->Q4 | 1392 us | 1392 us | 200.55 ms | 0.69% | 25.25 -> 27.84 ms | 0 |

All 12 runs returned rc=0 with `recover_status=ok` and `shadow_ready_rate=1.0`; `switch_cost_ms` is the engine-reported recover stall (KV install plus ownership switch) and the conversion is 0.64%-1.89% of it. The switch stall itself is ~200 ms in every group including G0 (which converts nothing), confirming that the stall is the migration protocol, not the precision.

**Q2->Q4 has the tightest and lowest worst case** (1.39-2.30 ms, against 1.28-3.36 ms for Q2->F32 and 1.58-3.80 ms for F32->Q4) because re-quantizing 2-bit blocks into 4-bit blocks never materializes a full FP32 window; its fastest run is not the absolute minimum (Q2->F32 has 1.28 ms) but its spread is the smallest and its maximum is 1.1 ms below the next best. That is the case that matters: it is what a G3 cluster does when a neighbour takes over, and it is also the only one of the three that needs no rollback (§5.3).

TPOT moves by -0.99 to +3.38 ms across the switch in these runs, with no consistent sign, so the ten-token windows on either side do not show a durable penalty. The greedy text after a migration is *not* compared to G0 here as a pass/fail — M1's `text_exact_vs_g0` is 0 for G1/G2/G3 by construction, since the promoted copy is a different format.

### 5.3 M2: real dropout, promotion, restart and rollback

Worker 1 is SIGKILLed at decode position 40-42; its two neighbours split the dead stage and promote their copies to the primary precision; at position 60-64 the worker is restarted, catches up and rejoins, and the neighbours demote back to the shadow format (`t4_rejoin_summary.json`, `t4_migration_takeover.csv` rows `M2_*`).

| Group | Kill/Rejoin | Convert | Convert total | Rollback | Gap before next token | Rejoin latency | Rejoin seen | Text LCP vs G0 | Char agreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 41/62 | none | 0 | 0 | 552.26 ms | 2407.6 ms | yes | — (reference) | — |
| G1 | 42/64 | Q2->F32 x4 | 24286 us (max 10731) | F32->Q2 x4 | 458.24 ms | 2256.0 ms | yes | 83 chars | 17.09% |
| G2 | 42/61 | F32->Q4 x4 | 11683 us (max 9567) | Q4->F32 x4 | 552.13 ms | 2563.9 ms | yes | 98 chars | 13.74% |
| G3 | 40/64 | Q2->Q4 x4 | 1001 us (max 412) | none needed | 552.54 ms | 2410.9 ms | yes | 83 chars | 15.95% |

Four things are worth stating explicitly:

- **The takeover works in all four groups.** `takeover_seen=true`, `completed=true`, 222 tokens emitted in every run, and G0 — which converts nothing — has the same ~552 ms gap as G2/G3. G1's 458 ms gap is the outlier, not the rule.
- **Conversion is 0.18%-5.30% of the gap.** G3's is the smallest at 1.001 ms total (0.18%), G1's the largest at 24.286 ms (5.30%) because promoting Q2 to F32 materializes full FP32 rows. Even the worst case leaves >94% of the pause to weight reload and relink.
- **G3 needs no rollback.** With primary Q4 and shadow Q2, the returned worker's layers are already in the format the neighbours hold, so `rollback_count=0` while G1 and G2 each roll back 4 times. Operationally that is a real argument for G3 as the failover configuration: the promote/demote pair collapses to one direction.
- **Recovery is lossy and the table shows the cost.** Text after a takeover shares only 83-98 characters with the G0 reference and 13.7%-17.1% of characters overall. That is not a bug in the takeover; it is what a Q2->F32 or Q2->Q4 promotion does to the history the model conditions on. The logits stay close — cosine 0.997 is the *static* figure from §5.1 — but greedy decoding amplifies a small shift into a different sentence within a few dozen tokens. The generated text stays fluent and on-topic in every case.

### 5.4 E3: heterogeneous takeover on the 5-node cluster

`nano1` (stage 3) is killed at position 42 with depth 3 — the only depth at which the two neighbours' covers meet (§2.2). G0 and G3 were run (`edge_failover.csv`):

| Run | Status | Rejoined | Rejoin | Catch-up steps | KV through | Takeover stall | Overhead | Convert | Convert total | TPOT before -> after | KV total | Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E3 G0 | ok-no-rejoin | **no** | — | 0 | — | 1209.6 ms | 7.7 ms | 0 | 0 | 65.03 -> 90.04 ms (x1.385) | 208.0 MB | 1.000 |
| E3 G3 | ok | **yes** | 6006.6 ms | 7 | 96 | 1036.5 ms | 5.2 ms | F_Q2_KV->F_Q4_KV x5 | 3121 us | 85.51 -> 191.50 ms (x2.240) | 33.0 MB | 0.159 |

Both takeovers succeeded with the same split (`prev=2 front=[18,21) next=4 back=[21,23)`) and both completed the 160-step episode.

**G0 did not rejoin, and the reason is structural rather than a mixed-precision problem.** Its status is `ok-no-rejoin`: takeover happened, decoding continued to the end of the 160-step episode, and no `[pool] node=... rejoined stage=...` line was ever emitted. Rejoin on this build is driven from the root — `maybeRejoinDroppedDevice` is called once per decode position in `edgevisor.cpp`, and the slot is only armed by `commitDroppedDevice`, which runs under `if (myNodeIndex == 0u)` at the end of the takeover. The CSV's `takeover_detail` records the split (`prev=2 front=[18,21) next=4 back=[21,23)`) but not the `myNode=` field the engine also prints, so this dataset cannot say which process emitted the line or whether the root ever armed a slot. What it does establish is the outcome: with F32/F32 the episode completed without a rejoin event, while the G3 episode on the same topology with the same split did rejoin. The honest reading is that the root-driven rejoin did not fire for G0 here; it is not evidence that F32 cannot recover, and it is not explained by KV precision, which G0 does not change.

**G3 rejoined in 6.0 s after 7 catch-up steps.** That number needs its denominator: `rejoin_ms` is wall time from the restart command to the `rejoined` line, so it includes the worker's process start, weight reload and KV catch-up, not just the transfer. Five Q2->Q4 conversions totalling 3121 us (0.30% of the 1036.5 ms takeover stall) are the precision-specific part; the other ~6 s is process and model reload on a Jetson.

**The measured cost is real and large.** Post-takeover TPOT is 2.24x the pre-takeover value on G3 (85.51 -> 191.50 ms; 193.33 ms after settling) and 1.385x on G0 (65.03 -> 90.04 ms). Note that the G3 *baseline* TPOT in this episode (85.51 ms) is already close to G0's post-takeover value, because the episode runs at depth 3 on a 5-stage pipeline, not at the depth-2 configuration of `edge_perf_summary.csv`. Both clusters pay a steady-state penalty after losing a node — two stages' work is now spread over the survivors' spare capacity — and the mixed-precision group starts from a slower baseline, so quoting the ratio without the absolute values would be misleading.

**What E3 does not prove.** It is one episode per group at one depth on one topology, with a single repeat. It shows the mechanism works across Vulkan+CUDA with a real SIGKILL and a real restart; it does not establish a distribution.

---

## 6. Selection guidance and reproduction

### 6.1 Choosing a group

| If the constraint is | Choose | Because |
| --- | --- | --- |
| Decode latency, TTFT, or output fidelity | **G1 F32/Q2** | Bit-exact logits and text (PPL delta 0.0000, Top-1 64/64), TPOT inside the repeat spread in 9/10 cells, and the shadow copy still 10.24x smaller (402.7 -> 39.3 MB at Llama s4096 d2). This is the default. |
| Fitting a longer context or a deeper redundancy on fixed memory | **G3 Q4/Q2** | 0.131-0.179 of the FP32 KV total, 0.098-0.125 on the redundant copy alone, and no rollback needed on rejoin. On the edge it turned a 5632 MB layout into 757.5 MB at 16384:2. |
| Q4 primary but you want an exact stand-by copy | **G2 Q4/F32** | Same accuracy as G3 (identical scalars, primary Q4 in both) and TPOT within -3.7%..+5.6% of it, but its shadow is full size, so it saves only the primary half and needs a Q4->F32 rollback on rejoin. Useful only when the stand-by must be exact. |
| Maximum redundancy depth at 4x T4 | **G1 or G3** | Both reach the geometry ceiling (14 Llama / 18 Qwen) at every budget measured; the Q2 shadow costs 10.24x fewer bytes (68.8 MB vs 704.6 MB at Llama s4096 d14), so it reaches caps that an FP32 shadow cannot fit at the same budget. |
| Never | Q2 primary | Not legal (`parseKvFloatTypeValue`), and the measurements explain why: Q4 already costs +0.96%..+4.56% PPL and 1-4 Top-1 flips per 64 tokens. |

The honest summary is that **G1 is free and G3 is cheap**, and the gap between them is a Decode-time dequantization cost that scales with context. There is no configuration here that is both maximally compact and latency-neutral.

### 6.2 What remains unproven

- 32k context on the edge under G3: the allocation works (369.3 MB, 2817 MB free) but end-to-end service was not demonstrated; the run stopped on `PP peer offline without ready shadow cache`.
- G1/G2 rejoin on E3: only G0 and G3 were run. G0's episode completed without a rejoin event; G1/G2 would need the same probe to say whether that is specific to F32/F32 or general to this topology.
- Steady-state post-takeover throughput across many episodes: one episode per group.
- Edge latency distributions: `edge_perf_summary.csv` holds one repeat per group, so its G1-faster-than-G0 result should be re-measured before it is quoted as a speedup.
- The `c79fceb` before/after is a commit quote (§4.3), not a controlled A/B in this dataset.

### 6.3 Reproduction

All scripts read only `data/` and launch the already-built binary; nothing in the C++ tree is modified. Figures and statistics:

```bash
cd experiments/mixed_precision_kv
python3 scripts/analyze_and_plot.py          # -> plots/*.png, plots/summary_stats.txt
```

The four measurement families, each idempotent and resumable (finished cells are skipped):

```bash
# Part A: KV memory matrix + max shadow depth (4x T4)
python3 scripts/run_t4_memory_and_budget.py --phase all

# Part B: latency matrix, then the [kv-perf] sweep (separate runs on purpose)
python3 scripts/run_t4_perf_matrix.py --phase perf
python3 scripts/run_t4_perf_matrix.py --phase ops

# Part C-1: teacher-forced PPL / logits / Top-1
python3 scripts/run_t4_quality.py

# Part C-2: M1 Algo2 migration (3 repeats) + M2 real dropout/rejoin
python3 scripts/run_t4_migration_and_takeover.py --phase all --repeats 3

# Part E on the 5-node cluster: memory ladder, latency, [kv-perf], E3 failover
python3 scripts/run_edge_cluster.py --part e1 --probe-extra 16384:2 32768:2 8192:8
python3 scripts/run_edge_cluster.py --part e2 --e2-quick
python3 scripts/run_edge_cluster.py --part e3 --e3-groups G0 G3 --e3-target nano1
```

The shared helpers in `t4_common.py` encode the two constraints that cost the most to rediscover: shadow depth must be pinned only through `EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS` (passing `--runtime-redundant-boundary-layers` silently lifts depth 1 to 2), and budgets must be expressed through `EDGEVISOR_FREE_BYTES_OVERRIDE` (`--memory-limit-gib` installs an RLIMIT_AS that CUDA's virtual reservations trip immediately).

### 6.4 File map

| File | Contents |
| --- | --- |
| `data/t4_memory_matrix.csv` | 288 rows, per (model, group, seq, depth, node): KV bytes, peak VRAM |
| `data/t4_max_shadow_depth.csv` | 96 rows: planner `shadow-cap`/`shadow-cap-mixed` caps and the measured depth ceiling |
| `data/t4_max_shadow_depth_ramp.csv` | 408 launched depth steps behind that summary |
| `data/t4_perf_summary.csv` / `t4_perf_runs.csv` | 40 cells x 3 repeats of TTFT/TPOT/ITL |
| `data/t4_op_timing_summary.csv` / `t4_op_timing.csv` | `[kv-perf]` totals and per-node rows |
| `data/t4_quality_matrix.csv` / `t4_quality_runs.csv` | PPL, logits metrics, Top-1, text agreement |
| `data/t4_migration_takeover.csv` | 12 M1 rows + 4 M2 rows |
| `data/t4_rejoin_summary.json` | M2 per-group detail: conversion, catch-up, rejoin, text agreement |
| `data/edge_memory_depth.csv` | 5-node KV memory over seq x depth |
| `data/edge_memory_probe.csv` | extreme-context probe incl. the 32k OOM and the G3 peer-offline stop |
| `data/edge_perf_summary.csv` / `edge_perf_runs.csv` | 5-node latency at seq=512 |
| `data/edge_op_timing.csv` | 5-node `[kv-perf]` per device |
| `data/edge_failover.csv` | E3 G0/G3 takeover and rejoin |
| `data/t4_digest.json` | flattened per-cell aggregates used to cross-check the CSVs |
| `plots/*.png` | the five figures |
| `plots/summary_stats.txt` | every number quoted above, re-derived from `data/` |
