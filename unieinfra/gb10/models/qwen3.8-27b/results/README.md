# Level 2 results (Qwen3.8-27B, GB10, `run.sh window`)

Summaries copied from the GB10 logs (`~/unieinfra-main/logs/<run>/metrics.json`). Full per-request
JSON from `vllm bench serve` stays on the box. Shapes: `unique` 1024 in / 128 out, `shared` 1024-token
shared prefix + 256 new / 128 out, `long` 6144 in / 128 out, `longshared` 6144-token shared prefix + 256 new.
`util` is `--gpu-memory-utilization 0.6` except for `main-bf16` (0.82, see below); the other serve flags are in
each `metrics.json`. `rev` is the commit each run was measured at. All runs but `main-bf16` predate the
2026-10-22 and 2026-11-22 rebases, so those hashes are not on the current branch.

| run | rev | what it tests | ready | KV | GSM8K |
|---|---|---|---|---|---|
| baseline-bf16 | 4d5ed6d0 | BF16 KV, no plugin | 482 s | 36.48 GB, 597504 slots, bfloat16 | 0.945 (n=200) |
| fp8-kv | 4d5ed6d0 | FP8 KV (`--kv-cache-dtype fp8_e4m3`), no plugin | 497 s | 36.66 GB, 1201152 slots, float8_e4m3fn | 0.970 (n=200) |
| plugin-fp8kv | cf5d6b15 | FP8 KV, plugin installed (inert for attention: `--attention-backend triton` locks the solution, kernel_zoo C4) | 497 s | 36.84 GB, 1207296 slots, float8_e4m3fn | 0.965 (n=200) |
| prefill-proof | 07696f3d | FP8 KV; `long` vs `longshared`: same 6144-token decode context, with and without its prefill | 497 s | 36.66 GB, 1201152 slots, float8_e4m3fn | - |
| main-bf16 | 7f9340825 | BF16 KV on the rebased branch (smg gateway in front, util 0.82), plugin installed | 769 s | 33.86 GB, 554496 slots, bfloat16 | - |
| e0-base-gsm8k | 7f9340825 | `main-bf16` flags again, GSM8K only (`unique` c=1 as a check) | 754 s | 37.42 GB, 612864 slots, bfloat16 | 0.925 (n=200) |
| e1-fp8kv | 7f9340825 | `main-bf16` + `--kv-cache-dtype fp8_e4m3` | 753 s | 35.92 GB, 1176576 slots, float8_e4m3fn | 0.935 (n=200) |
| e2-bf16state | 7f9340825 | `main-bf16` + `--mamba-ssm-dtype bfloat16` (GDN state in BF16) | 769 s | 36.14 GB, 592128 slots, bfloat16 | 0.935 (n=200) |
| e3-mixed | 7f9340825 | `main-bf16` + `--enable-mixed-batch` | 754 s | 37.04 GB, 606720 slots, bfloat16 | - |
| e4-ctl-c8192 | 7f9340825 | `main-bf16` + FP8 KV + BF16 GDN state (E1 and E2 together) | 738 s | 36.24 GB, 1187328 slots, float8_e4m3fn | 0.915 (n=200) |
| e4-ctl-c2048 | 7f9340825 | `e4-ctl-c8192` with `--chunked-prefill-size 2048` | 452 s | 36.94 GB, 1210368 slots, float8_e4m3fn | - |
| e4-fp8w-c2048 | 7f9340825 | `e4-ctl-c2048` on `Qwen/Qwen3.8-27B-FP8` (128x128 block FP8 weights) | 301 s | 59.58 GB, 1952256 slots, float8_e4m3fn | 0.930 (n=200) |
| e4b-fp8w-c8192 | 54b541cc7 | `e4-fp8w-c2048` at `--chunked-prefill-size 8192`, with the SM12x FlashInfer FP8 row chunks | 512 s | 57.23 GB, 1873920 slots, float8_e4m3fn | - |
| e5-base | 7f9340825 | `e4-fp8w-c2048` again, `unique` at c=1/4/64 (E5's control) | 302 s | 60.19 GB, 1970688 slots, float8_e4m3fn | 0.935 (n=200) |
| e5-mtp1 | 7f9340825 | `e5-base` + `--speculative-algorithm MTP --speculative-num-steps 1` | 316 s | 55.78 GB, 1718784 slots, float8_e4m3fn | 0.930 (n=200) |
| e5-mtp2 | 7f9340825 | `e5-base` + MTP, 2 steps | 332 s | 55.18 GB, 1700352 slots, float8_e4m3fn | 0.920 (n=200) |
| e5-mtp3 | 7f9340825 | `e5-base` + MTP, 3 steps | 332 s | 54.93 GB, 1692672 slots, float8_e4m3fn | 0.925 (n=200) |
| e5b-mtp3-fp8head | 8079924ea | `e5-mtp3` + `--speculative-draft-lm-head-quantization fp8` | 316 s | 53.29 GB, 1641984 slots, float8_e4m3fn | 0.925 (n=200) |
| e7-stack | 8079924ea | FP8 weights (row-chunked GEMM) + FP8 KV + BF16 GDN state + MTP 3 steps with the FP8 draft head; full bench | 316 s | 53.29 GB, 1641984 slots, float8_e4m3fn | 0.9227 (n=1319) |

Readings (details in `../../../plan.md` §2 and `../../../kernel_zoo.md` §E):

- c=1 TPOT 223-225 ms = 52 GB of BF16 weights at ~233 GB/s, 85% of the 273 GB/s bus: BF16 decode is at its ceiling.
- FP8 KV: +0-7% throughput, 2x KV slots, GSM8K 0.97 vs 0.945; no downside measured.
- The plugin changed nothing here because `--attention-backend triton` keeps its FlashInfer decode from being selected.
- `prefill-proof`: at c=64 the same 6144-token decode context runs at TPOT 435 ms without its prefill and 1998 ms with it;
  the prefill stalls (`enable_mixed_batch` off) are ~80% of the long-prompt TPOT, not the KV reads.
- `main-bf16`: the engine now sizes the KV cache as the free memory after the weights less (1 - util) of the
  total, so util 0.6 left 8.8 GB (170496 slots) and c=64 queued; 0.82 restores ~34 GB. Decode matches
  `baseline-bf16` (c=1 TPOT 224-226 ms) and `shared` c=64 is 16% faster. `unique` c=64 keeps the throughput
  (87.5 vs 90.0 tok/s) with TTFT 1.8x and TPOT 0.9x. Prefill is compute-bound: a fresh server given 64
  1024-token prompts at once fills every round with 8 of them (8192 tokens, ~5.7 s, ~1440 tok/s, ~78 TFLOPS),
  so the burst takes ~45 s to prefill; later rounds that see prompts arrive one at a time run 1024 tokens in
  ~0.79 s, about the same rate. The TTFT gap is most likely the scheduler favouring decodes over new
  prefills (lower TPOT, same throughput), not a smaller prefill round; the `4d5ed6d0` scheduler is not on
  this branch to compare.

- E1-E3 (`../opt-plan.md` §4) change one flag each against `main-bf16`, with `unique` and `long` at c=1 and 64:
  - FP8 KV doubles the slots (1.92x) and keeps GSM8K (0.935); `unique` c=64 TPOT 544 -> 494 ms, `long` c=64
    1762 -> 1503 ms, throughput +4% / +12%.
  - BF16 GDN state: `unique` c=64 TPOT 544 -> 468 ms and 87.5 -> 95.7 tok/s (+9%), close to the 44 ms per step
    the E0 profile predicts; GSM8K 0.935.
  - Mixed batch moves the wait from TTFT to TPOT without changing throughput: `long` c=64 TTFT p50
    137 -> 29 s, TPOT p50 1762 -> 2621 ms, 21.5 -> 22.5 tok/s. Prefill is compute-bound and the GPU is never
    idle (E0), so running prefill inside decode steps only reorders the same work.
  - `long` c=64 TPOT varies by ~200 ms between runs (E2 gains 200 ms there without touching the KV, and
    `fp8-kv` lost 109 ms to `baseline-bf16`); read the `long` c=64 differences above as approximate.
- E4 (`../opt-plan.md` §5): FP8 weights against a BF16 control with the same flags and chunk size:
  - c=1 TPOT 226 -> 130 ms (4.3 -> 7.5 tok/s, 1.74x): decode reads ~27 GB instead of ~52 GB.
  - `unique` c=64 94.8 -> 142.9 tok/s (+51%), `long` c=64 23.6 -> 34.0 tok/s (+44%); GSM8K 0.930.
  - Prefill: `long` c=1 TTFT 4.85 -> 2.86 s, ~2150 tok/s for a 6144-token prompt.
  - Chunk 2048 is there because FlashInfer's FP8 block-scale GEMM, which selection picks at every M
    but 17-32 on sm_121, slows down past M ~3072: at M=8192 it is 2x slower than BF16, while Triton is
    1.3x faster and FlashInfer at M <= 2048 is ~1.7x faster per token. With BF16 weights the smaller
    chunk costs ~3% (`e4-ctl-c8192` vs `e4-ctl-c2048`).
  - FP8 KV + BF16 state together give 97.7 tok/s on `unique` c=64 (+12% over `main-bf16`); their GSM8K
    is 0.915 against 0.935 for each flag alone, within the +-1.8 pt sampling error of 200 questions.
- E4b (`../opt-plan.md` §5.4): with FlashInfer's FP8 GEMM split into L2-sized row chunks on SM12x, the
  FP8 weights serve at chunk 8192 as well as at 2048: `unique` c=64 146.1 vs 142.9 tok/s, `long` c=64 34.3
  vs 34.0 tok/s, c=1 TPOT 130 ms. `long` c=1 TTFT is 3.34 s against 2.86 s at chunk 2048, and startup
  takes 512 s against 301 s.
- E5 (`../opt-plan.md` §6): MTP speculative decoding on the FP8 weights, against `e5-base`:
  - `unique` c=1: 7.5 -> 9.9 / 10.3 / 11.3 tok/s with 1 / 2 / 3 steps (1.32x / 1.37x / 1.51x); TPOT p50
    130 -> 93 / 86 / 75 ms.
  - Mean accepted tokens per step (draft plus bonus), from the server log: 1.66 / 2.08 / 2.38 on the
    benchmark prompts, 1.90 / 2.66 / 3.29 on GSM8K.
  - Each verify step costs more than a plain decode step: TPOT x accepted is ~154 / ~180 / ~179 ms against
    130 ms, so 3 steps keep only 63% of their acceptance.
  - c=4 peaks at 2 steps (27.4 -> 34.1 tok/s, 1.24x); c=64 is flat (145.9 -> ~150 tok/s) with TPOT p50
    314 -> 347-367 ms. GSM8K 0.920-0.930 against 0.935.
  - `run.sh` read the KV size from the last per-pool allocation line, which is the draft's pool when
    speculation is on (it reported 3.2-3.3 GB). It now reads the startup memory summary; the E5
    `metrics.json` files carry the corrected values.
- E5b (`../opt-plan.md` §6.3): the draft reads a 128x128 block-FP8 copy of the 2.5 GB LM head
  (`--speculative-draft-lm-head-quantization fp8`). With 3 MTP steps, `unique` c=1 runs at 13.4 tok/s
  (TPOT p50 59 ms), 1.79x `e5-base` against 1.51x with the BF16 head; c=4 46.1 tok/s (1.68x), c=64 157.1.
  The acceptance does not move (2.42 bench / 3.28 GSM8K against 2.38 / 3.29), GSM8K 0.925. The copy adds
  1.2 GB of draft weights, and the KV cache shrinks by as much.
- E7 (`../opt-plan.md` §7): everything that passed, on the full bench against `main-bf16`: `unique` c=1
  4.3 -> 14.9 tok/s (3.44x), c=64 87.5 -> 159.4 (1.82x); `shared` c=64 141.8 -> 281.0 (1.98x); `long` c=1
  3.8 -> 10.2 (2.66x), c=64 21.5 -> 35.5 (1.65x). TTFT p50 and TPOT p50 drop at every point (`unique` c=64
  TTFT 28.2 -> 2.3 s). GSM8K 0.9227 on all 1319 questions.

## baseline-bf16

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 1 | 3.7 | 4.75 s | 233 ms | 234 ms |
| long | 4 | 11.0 | 12.61 s | 247 ms | 337 ms |
| long | 16 | 21.4 | 30.30 s | 426 ms | 820 ms |
| long | 64 | 22.8 | 107.84 s | 1934 ms | 2294 ms |
| shared | 1 | 4.4 | 0.61 s | 225 ms | 226 ms |
| shared | 4 | 16.3 | 1.45 s | 234 ms | 246 ms |
| shared | 16 | 54.4 | 4.95 s | 256 ms | 291 ms |
| shared | 64 | 122.4 | 9.44 s | 441 ms | 490 ms |
| unique | 1 | 4.3 | 1.04 s | 223 ms | 225 ms |
| unique | 4 | 15.7 | 3.02 s | 234 ms | 248 ms |
| unique | 16 | 48.5 | 6.21 s | 260 ms | 318 ms |
| unique | 64 | 90.0 | 15.44 s | 597 ms | 692 ms |

## fp8-kv

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 1 | 3.8 | 4.64 s | 232 ms | 234 ms |
| long | 4 | 11.2 | 11.34 s | 243 ms | 349 ms |
| long | 16 | 22.2 | 29.35 s | 412 ms | 791 ms |
| long | 64 | 24.4 | 76.16 s | 2043 ms | 2598 ms |
| shared | 1 | 4.3 | 0.60 s | 226 ms | 227 ms |
| shared | 4 | 16.3 | 1.45 s | 235 ms | 246 ms |
| shared | 16 | 52.1 | 4.95 s | 256 ms | 337 ms |
| shared | 64 | 124.5 | 7.37 s | 439 ms | 491 ms |
| unique | 1 | 4.3 | 1.03 s | 224 ms | 227 ms |
| unique | 4 | 15.7 | 3.03 s | 234 ms | 248 ms |
| unique | 16 | 48.7 | 6.22 s | 262 ms | 315 ms |
| unique | 64 | 92.0 | 15.57 s | 582 ms | 694 ms |

## plugin-fp8kv

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 1 | 3.8 | 4.65 s | 232 ms | 233 ms |
| long | 4 | 11.3 | 12.21 s | 260 ms | 330 ms |
| long | 16 | 22.3 | 29.14 s | 410 ms | 792 ms |
| long | 64 | 24.4 | 80.46 s | 1986 ms | 2588 ms |
| shared | 1 | 4.3 | 0.60 s | 225 ms | 227 ms |
| shared | 4 | 16.2 | 1.41 s | 235 ms | 246 ms |
| shared | 16 | 52.3 | 4.80 s | 256 ms | 337 ms |
| shared | 64 | 125.2 | 7.54 s | 437 ms | 487 ms |
| unique | 1 | 4.3 | 1.01 s | 225 ms | 226 ms |
| unique | 4 | 15.5 | 3.10 s | 234 ms | 255 ms |
| unique | 16 | 49.0 | 6.05 s | 257 ms | 301 ms |
| unique | 64 | 92.6 | 12.78 s | 577 ms | 694 ms |

## prefill-proof

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 16 | 19.6 | 40.63 s | 501 ms | 787 ms |
| long | 64 | 24.5 | 78.01 s | 1998 ms | 2581 ms |
| longshared | 16 | 46.5 | 4.70 s | 263 ms | 423 ms |
| longshared | 64 | 115.9 | 10.01 s | 435 ms | 501 ms |

## main-bf16

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 1 | 3.8 | 4.72 s | 226 ms | 226 ms |
| long | 4 | 9.3 | 17.11 s | 304 ms | 432 ms |
| long | 16 | 16.9 | 46.66 s | 584 ms | 901 ms |
| long | 64 | 21.5 | 136.87 s | 1762 ms | 2841 ms |
| shared | 1 | 4.4 | 0.54 s | 225 ms | 225 ms |
| shared | 4 | 16.1 | 1.11 s | 241 ms | 246 ms |
| shared | 16 | 55.7 | 3.26 s | 256 ms | 287 ms |
| shared | 64 | 141.8 | 10.34 s | 388 ms | 406 ms |
| unique | 1 | 4.3 | 1.02 s | 224 ms | 224 ms |
| unique | 4 | 15.6 | 2.98 s | 232 ms | 246 ms |
| unique | 16 | 47.4 | 6.67 s | 278 ms | 318 ms |
| unique | 64 | 87.5 | 28.24 s | 544 ms | 733 ms |

## e0-base-gsm8k

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| unique | 1 | 4.3 | 1.01 s | 226 ms | 226 ms |

## e1-fp8kv

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 1 | 3.8 | 4.62 s | 227 ms | 228 ms |
| long | 64 | 24.0 | 149.62 s | 1503 ms | 2620 ms |
| unique | 1 | 4.3 | 1.02 s | 226 ms | 226 ms |
| unique | 64 | 90.6 | 28.11 s | 494 ms | 686 ms |

## e2-bf16state

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 1 | 3.8 | 4.69 s | 227 ms | 228 ms |
| long | 64 | 23.2 | 154.71 s | 1562 ms | 2713 ms |
| unique | 1 | 4.3 | 1.00 s | 226 ms | 226 ms |
| unique | 64 | 95.7 | 27.37 s | 468 ms | 641 ms |

## e3-mixed

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 1 | 3.8 | 4.70 s | 228 ms | 228 ms |
| long | 64 | 22.5 | 28.83 s | 2621 ms | 2780 ms |
| unique | 1 | 4.3 | 1.01 s | 226 ms | 226 ms |
| unique | 64 | 87.4 | 18.05 s | 590 ms | 717 ms |

## e4-ctl-c8192

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 1 | 3.8 | 4.63 s | 226 ms | 226 ms |
| long | 64 | 24.4 | 155.27 s | 1432 ms | 2582 ms |
| unique | 1 | 4.3 | 1.01 s | 225 ms | 225 ms |
| unique | 64 | 97.7 | 27.79 s | 440 ms | 632 ms |

## e4-ctl-c2048

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 1 | 3.8 | 4.85 s | 227 ms | 227 ms |
| long | 64 | 23.6 | 154.06 s | 1505 ms | 2678 ms |
| unique | 1 | 4.3 | 1.01 s | 226 ms | 226 ms |
| unique | 64 | 94.8 | 24.98 s | 482 ms | 665 ms |

## e4-fp8w-c2048

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 1 | 6.6 | 2.86 s | 131 ms | 131 ms |
| long | 64 | 34.0 | 107.35 s | 1054 ms | 1869 ms |
| unique | 1 | 7.5 | 0.62 s | 130 ms | 130 ms |
| unique | 64 | 142.9 | 17.31 s | 315 ms | 442 ms |

## e4b-fp8w-c8192

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 1 | 6.4 | 3.34 s | 131 ms | 131 ms |
| long | 64 | 34.3 | 108.31 s | 1034 ms | 1847 ms |
| unique | 1 | 7.5 | 0.63 s | 130 ms | 130 ms |
| unique | 64 | 146.1 | 19.51 s | 287 ms | 423 ms |

## e5-base

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| unique | 1 | 7.5 | 0.62 s | 130 ms | 130 ms |
| unique | 4 | 27.4 | 2.05 s | 131 ms | 138 ms |
| unique | 64 | 145.9 | 16.23 s | 314 ms | 440 ms |

## e5-mtp1

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| unique | 1 | 9.9 | 0.66 s | 93 ms | 127 ms |
| unique | 4 | 31.9 | 0.89 s | 98 ms | 145 ms |
| unique | 64 | 149.5 | 2.31 s | 367 ms | 667 ms |

## e5-mtp2

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| unique | 1 | 10.3 | 0.69 s | 86 ms | 145 ms |
| unique | 4 | 34.1 | 0.90 s | 92 ms | 167 ms |
| unique | 64 | 150.6 | 2.11 s | 358 ms | 700 ms |

## e5-mtp3

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| unique | 1 | 11.3 | 0.72 s | 75 ms | 152 ms |
| unique | 4 | 31.9 | 0.95 s | 88 ms | 189 ms |
| unique | 64 | 149.7 | 2.16 s | 347 ms | 820 ms |

## e5b-mtp3-fp8head

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| unique | 1 | 13.4 | 0.68 s | 59 ms | 129 ms |
| unique | 4 | 46.1 | 0.94 s | 80 ms | 92 ms |
| unique | 64 | 157.1 | 2.11 s | 331 ms | 731 ms |

## e7-stack

| shape | c | out tok/s | TTFT p50 | TPOT p50 | TPOT p99 |
|---|---|---|---|---|---|
| long | 1 | 10.2 | 3.35 s | 65 ms | 129 ms |
| long | 4 | 21.2 | 3.63 s | 126 ms | 298 ms |
| long | 16 | 31.6 | 6.60 s | 397 ms | 945 ms |
| long | 64 | 35.5 | 12.81 s | 1467 ms | 3719 ms |
| shared | 1 | 13.7 | 0.37 s | 64 ms | 96 ms |
| shared | 4 | 48.5 | 0.59 s | 70 ms | 90 ms |
| shared | 16 | 138.9 | 0.65 s | 92 ms | 192 ms |
| shared | 64 | 281.0 | 0.96 s | 177 ms | 410 ms |
| unique | 1 | 14.9 | 0.68 s | 62 ms | 72 ms |
| unique | 4 | 43.2 | 0.89 s | 70 ms | 149 ms |
| unique | 16 | 92.2 | 1.26 s | 129 ms | 260 ms |
| unique | 64 | 159.4 | 2.28 s | 320 ms | 744 ms |
