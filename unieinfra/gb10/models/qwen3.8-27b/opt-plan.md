# Qwen3.8-27B on GB10：優化實驗計畫

TS 已能在 GB10 上服務 Qwen3.8-27B（level 1 21/21、level 2 全過，`results/main-bf16/`）。
這份文件列出接下來最可能有效的優化，每項都寫成**可以被實驗推翻的假設**：
依據、預期數字、怎麼量、怎樣算過。先寫下預期，再跑實驗對答案。
長期的研究方向與工作包在 `../../plan.md`（WP 編號沿用），這裡只管「下一輪要跑的實驗」。

## 0. 基準與瓶頸拆解

基準：`main-bf16`（rev ef3f2c27e，BF16 權重、BF16 KV、util 0.82，KV 33.9 GB / 554,496 slots）。

| shape | c | out tok/s | TTFT p50 | TPOT p50 |
|---|---|---|---|---|
| unique 1024/128 | 1 | 4.3 | 1.02 s | 224 ms |
| unique 1024/128 | 64 | 87.5 | 28.2 s | 544 ms |
| shared 1024+256/128 | 64 | 141.8 | 10.3 s | 388 ms |
| long 6144/128 | 64 | 21.5 | 137 s | 1762 ms |

### 0.1 decode 每一步讀多少 byte（估算，E0 要驗證）

模型：64 層 = 48 層 GDN（linear attention）+ 16 層 full attention（4 KV heads × head_dim 256），vocab 248,320（lm_head 不共用）。

| 項目 | 每步讀寫量 | 273 GB/s × 85% 下的時間 |
|---|---|---|
| 權重（BF16） | ~52 GB（含 lm_head 2.5 GB） | ~225 ms（c=1 實測 224 ms，吻合） |
| GDN 遞迴 state（FP32） | 每個 request 48 層 × 48 heads × 128 × 128 × 4 B = 151 MB，讀 + 寫；c=64 → ~19 GB | ~83 ms |
| KV cache（BF16） | 每 token 16 層 × 2 × 4 × 256 × 2 B = 64 KB；unique c=64（~1.1K ctx）~4.5 GB；long c=64（~6.2K ctx）~25 GB | ~19 ms / ~110 ms |

- **c=1**：權重就佔滿 225 ms，**只有「少搬 byte」（量化）或「每步多吐 token」（推測解碼）能讓它變快**。
- **unique c=64**：TPOT 544 ms ≈ 權重 225 + GDN state ~83 + KV ~19，剩下 ~200 ms 推測是 prefill 輪次夾在 decode 中間（`enable_mixed_batch` 關閉）。
- **long c=64**：TPOT 1762 ms，舊的 `prefill-proof` 實驗已證實同樣 decode 量沒有 prefill 干擾時只要 435 ms → **主因是 prefill 打斷 decode**，其次是 KV（~110 ms）。

### 0.2 prefill

- 剛啟動的 server 一次收到 64 個 1024-token prompt 時，每輪塞滿 8192 tokens，每輪約 5.7 s → ~1,440 tok/s、~78 TFLOPS，接近 BF16 上限（約 100 TFLOPS）。
- **prefill 被算力綁住**，要更快只能換到 FP8 / FP4 tensor core。

## 1. 假設清單（依預期效益 × 把握度排序）

| # | 假設 | 改什麼 | 預期 | 把握 | 主要風險 |
|---|---|---|---|---|---|
| H1 | FP8 權重讓 decode byte 減半、prefill 算力加倍 | `Qwen/Qwen3.8-27B-FP8`（官方，block 128×128，30.9 GB） | c=1 TPOT 224 → ~120 ms（~8 tok/s）；prefill ~1,440 → ≥ 2,200 tok/s | 高 | FP8 blockscale GEMM 在 sm_121 選到哪個 kernel、tile 是否超過 101 KB smem |
| H2 | 原生 MTP head 推測解碼讓每步吐 >1 token | `--speculative-algorithm MTP`（模型自帶 `mtp_num_hidden_layers: 1`） | c=1 每步接受 ~2–2.5 token → 單流 ×2 左右；c=64 效益小 | 中 | MTP / verify 在 Triton + sm_121 路徑能不能跑；接受率未知 |
| H3 | GDN state 存 BF16 讓高併發 decode 少搬一半 state | `--mamba-ssm-dtype bfloat16` | unique c=64 TPOT −35 ~ −45 ms；c=1 幾乎不變（E0：−44 ms） | 高（E0） | 精度：GSM8K 掉分 |
| H4 | prefill 與 decode 同輪，消除 decode 等 prefill 的停頓 | `--enable-mixed-batch` | long c=64 TPOT 1762 → < 900 ms；unique c=64 TPOT 544 → < 450 ms；TTFT 可能變好或變差 | 中 | 每輪變長、TTFT p99 惡化；與 prefill graph 的互動 |
| H5 | FP8 KV 讓 KV 讀量減半、slots 加倍 | `--kv-cache-dtype fp8_e4m3` | long c=64 TPOT −50 ms 量級；slots ×2；舊版實測 throughput +0–7% | 高 | 低；舊版已驗證，main 上要重測 |
| H6 | NVFP4 權重再把 byte 減半 | `nvidia/Qwen3.8-27B-NVFP4-QAD`（19.9 GB） | c=1 TPOT ~75–85 ms（~12 tok/s） | 低中 | sm_121 的 FP4 kernel / PTX 支援；放在 H1 之後 |

組合目標（H1 + H2 + H3 + H4 + H5 全部成立時）：c=1 單流 ≥ 15 tok/s，unique c=64 throughput ≥ 1.8x 基準，GSM8K ≥ 0.90。

不在這一輪的：啟動時間 769 s（WP8，零拷貝載入，影響開發效率但不影響 throughput）、共用前綴只讀一次（WP6，要先有 H4）、tree speculation（WP3 後段）。

## 2. 實驗

規則：

- **一次只改一個變數**，其他 serve 參數與 `main-bf16` 相同；疊加只在單項都量過之後做（E7）。
- 同一個 `run.sh window`、同一個 `vllm bench serve`；結果進 `results/<label>/metrics.json` 與 `results/README.md`。
- 改權重、量化或 state dtype 的實驗都要跑 GSM8K（`GB10_EVAL_LIMIT=200`），門檻 ≥ 0.90，且比基準掉 ≤ 1 pt。
- 篩選用短版 bench（`GB10_CONCURRENCY="1 64"`、`GB10_BENCH_SHAPES="unique long"`，約 40 分鐘）；通過的再跑完整版。
- 每次在 GB10 上跑之前，先確認沒有其他人的 GPU process（GB10 是共用機）。

| 實驗 | 驗證 | 做法 | 判準（過 / 不過） | GB10 時間 |
|---|---|---|---|---|
| E0 profile | §0.1 的拆解 | 對 c=1 與 unique c=64 各錄一段 decode（torch profiler 或 nsys），拆出 GEMM / GDN / attention / 其他，以及 prefill 輪次佔比 | 各項與估算差 < 30% 就照計畫走；差很多就先改計畫 | ~30 分 |
| E1 FP8 KV | H5 | `--kv-cache-dtype fp8_e4m3` + 短版 bench + GSM8K | slots ≥ 1.9x；long c=64 TPOT 下降；GSM8K 不掉 | ~1 小時 |
| E2 BF16 state | H3 | `--mamba-ssm-dtype bfloat16` + 短版 bench + GSM8K | unique c=64 TPOT −25 ms 以上；GSM8K 掉 ≤ 1 pt | ~1 小時 |
| E3 mixed batch | H4 | `--enable-mixed-batch` + 短版 bench | long c=64 TPOT p50 < 900 ms，throughput 不降 | ~40 分 |
| E4 FP8 權重 | H1 | 本地先確認 kernel 選擇與 plugin `unieinfra_mm_fp8_blockscale_sm120` 的接線；GB10 下載 FP8 checkpoint，microbench GEMM（M = 1/16/64/1024），再跑完整 bench + GSM8K | c=1 TPOT ≤ 130 ms；prefill ≥ 2,000 tok/s；GSM8K 掉 ≤ 1 pt | 下載 + ~2 小時 |
| E5 MTP | H2 | `--speculative-algorithm MTP`，num-steps 1 / 2 / 3 各量 c=1、c=4；記錄接受長度 | c=1 tok/s ≥ 1.6x 同權重基準 | ~1.5 小時 |
| E6 NVFP4 | H6 | 先確認 sm_121 上的 FP4 GEMM 路徑；能跑才下載量測 | c=1 TPOT ≤ 90 ms；GSM8K 掉 ≤ 1.5 pt | 視 kernel 狀況 |
| E7 疊加 | 組合目標 | E1–E5 中過關的全部打開，跑完整 bench + GSM8K | §1 的組合目標 | ~2 小時 |

建議順序：**E0 → E1 → E2 → E3**（只改 flag，便宜，順便校正 §0.1 的模型）→ **E4**（最大單項效益）→ **E5** → E7；E6 視 E4 結果。
E1–E3 不改程式碼，一個 GB10 時段（約 3 小時）可以跑完；E4 需要先在本地做接線與測試。

## 3. E0 結果（nsys，rev ef3f2c27e，2026-11-30）

做法：`nsys launch --cuda-graph-trace=node` 起 `ts serve`，用 `nsys start/stop` 按時間錄
（`ts serve` 的 gateway 不轉送 `/start_profile`：`start_profile is not supported over ZMQ`）。
bench 一次送滿 c 個、輸出等長，所以 c=64 是「一波 prefill、一波 decode」交替；decode 段在該波 prefill 結束後才錄。

### 3.1 decode 每一步

| | c=1 | c=64（unique 1K ctx，無 prefill 夾雜） |
|---|---|---|
| step 時間 | 226 ms | 362 ms |
| 權重 GEMM / GEMV | 98.5%（~223 ms） | 68%（~247 ms） |
| GDN decode（state 讀寫） | 0.6% | 24%（~88 ms） |
| full attention（KV 讀取） | 0.3% | 6%（~23 ms） |
| norm / sampling / 其他 | 0.6% | 1.4% |
| GPU 閒置 | 0% | 0% |

每個 kernel 都貼著頻寬上限（273 GB/s × 85%）：

- gate_up GEMM 1.69 ms（上限 1.54）、down GEMM 0.85 ms（上限 0.77）。
- GDN decode 每層 1.79 ms（state 讀 + 寫上限 1.74）。
- attention 每層 1.31 ms（KV 上限 1.30）。

結論：

- **§0.1 的拆解成立**：GDN state 估 83 ms、實測 88 ms；KV 估 19 ms、實測 23 ms。
- **kernel 本身沒有可調的空間**，GPU 沒有閒置、每個 kernel 都在頻寬上限。只能從「少搬 byte」和「不讓 decode 等」下手。
- unique c=64 的 TPOT p50 544 ms 減去純 decode 362 ms，約 **180 ms（三分之一）是 decode 等 prefill**，即 H4 的空間。

### 3.2 prefill（一個 8192-token forward，約 5.7 s）

| 項目 | 比例 |
|---|---|
| GEMM | 76%（約 100 TFLOPS，已到 BF16 上限） |
| full attention（`_fwd_kernel`） | 9% |
| norm | 4.4% |
| `act_and_mul` | 4.2% |
| `_zero_page_fields_kernel` | 3.4%（每次 50 ms） |
| GDN chunk prefill | 5% |

GEMM 已在上限，prefill 只能靠 FP8 / FP4 GEMM（H1 / H6）；非 GEMM 的 24% 是之後的次要目標。

### 3.3 對假設的修正

| # | 原預期 | E0 之後的預期（unique c=64 decode step 362 ms 為基準） |
|---|---|---|
| H1 FP8 權重 | c=1 TPOT ~120 ms | 不變；c=64 GEMM 247 → ~125 ms，step 362 → ~240 ms |
| H3 BF16 state | c=64 TPOT −35 ~ −45 ms | **−44 ms**（GDN 88 → 44），把握提高為「高」 |
| H4 mixed batch | long c=64 TPOT < 900 ms | 另加：unique c=64 TPOT 544 → 接近 362 ms（拿回 ~180 ms 的等待） |
| H5 FP8 KV | long c=64 −50 ms 量級 | 1K ctx −11 ms（小）；6K ctx 約 −60 ms |

H1 + H3 + H5 疊加後，c=64 的 decode step 估計約 125 + 44 + 12 ≈ **180 ms，是現在的一半**；再加上 H4 拿掉 prefill 等待，TPOT 接近這個數字。

## 4. E1–E3 結果（rev 7f9340825，2026-11-30）

每組只比 `main-bf16` 多一個 flag；短版 bench（`unique` / `long` × c=1 / 64）。同一份 flag 重跑的 GSM8K 基準是 **0.925**（`e0-base-gsm8k`）。

| | main-bf16 | E1 FP8 KV | E2 BF16 state | E3 mixed batch |
|---|---|---|---|---|
| KV slots | 554,496（同 flag 重跑 612,864） | **1,176,576（1.92x）** | 592,128 | 606,720 |
| c=1 TPOT | 224 ms | 226 ms | 226 ms | 226 ms |
| unique c=64 tok/s | 87.5 | 90.6（+4%） | **95.7（+9%）** | 87.4 |
| unique c=64 TPOT p50 | 544 ms | 494 ms | **468 ms** | 590 ms |
| unique c=64 TTFT p50 | 28.2 s | 28.1 s | 27.4 s | **18.1 s** |
| long c=64 tok/s | 21.5 | **24.0（+12%）** | 23.2 | 22.5 |
| long c=64 TPOT p50 | 1762 ms | **1503 ms** | 1562 ms | 2621 ms |
| long c=64 TTFT p50 | 136.9 s | 149.6 s | 154.7 s | **28.8 s** |
| GSM8K（n=200） | 0.925 | 0.935 | 0.935 | 未測（不改數值） |

判定：

| 實驗 | 判準 | 結果 |
|---|---|---|
| E1 FP8 KV | slots ≥ 1.9x；long c=64 TPOT 下降；GSM8K 不掉 | **過**（1.92x；−259 ms；+1 pt） |
| E2 BF16 state | unique c=64 TPOT −25 ms 以上；GSM8K 掉 ≤ 1 pt | **過**（−76 ms；+1 pt） |
| E3 mixed batch | long c=64 TPOT p50 < 900 ms，throughput 不降 | **不過**（TPOT 變成 2621 ms；throughput 持平） |

解讀：

- **H5 成立，但幅度要打折**。E2 沒動 KV，long c=64 TPOT 也少了 200 ms；舊版的 `fp8-kv` 對 `baseline-bf16` 反而多了 109 ms。所以 long c=64 的 TPOT 每次重跑會差約 200 ms，E1 的 −259 ms 裡只有一部分是 FP8 KV 的功勞。slots 加倍是確定的，但這組 bench（64 × 6K ≈ 40 萬 token）用不到那麼多 slots，所以要更長的 context 或更高的併發才看得出差別。
- **H3 成立**：unique c=64 TPOT 少了 76 ms，E0 預測是 44 ms，方向一致，多出來的部分在噪音範圍內。GSM8K 沒有掉。
- **H4 不成立**。mixed batch 不會讓 prefill 變便宜，只是把 prefill 的 token 塞進每一個 decode step。E0 已經量到 GPU 閒置 0%，所以「decode 等 prefill」那 ~180 ms 不是空轉，而是 GPU 在做 prefill。換了順序，總工作量不變：throughput 持平，TTFT 大幅變好（long 137 → 29 s），TPOT 變差。結論是 mixed batch 是 TTFT 和 TPOT 之間的取捨開關，不是加速；要縮短那段等待，只能讓 prefill 本身變快（H1 FP8 GEMM）。
- 預設保留：FP8 KV + BF16 state（E7 疊加時一起開）；mixed batch 預設關，需要 TTFT SLO 的部署再開。

下一步：

1. **E4 FP8 權重**（最大單項效益：c=1 和 prefill 都直接受益）。本地先確認 sm_121 上 FP8 blockscale GEMM 選到哪個 kernel、以及 plugin 的接線，再上 GB10 下載 checkpoint 量測。
2. 下一次上 GB10 時，順便把 E1 + E2 疊加起來跑一次，同時重跑一次 `main-bf16` 的 c=64，量出同一時段的噪音。

## 5. E4 結果：FP8 權重（rev 7f9340825，2026-11-30）

### 5.1 GEMM microbench（GB10，CUDA graph 計時）

- 註冊的 FP8 block-scale GEMM 只有 Triton 和 FlashInfer。這個 image 的 DeepGEMM 沒有 SM120 kernel；plugin 的 gemm 在 main 上沒有註冊。selector 除了 M=17–32 選 Triton 以外，其他 M 都選 FlashInfer。
- decode（M ≤ 256）：6 種 shape 的 FP8 都是 BF16 的 2 倍快，210–240 GB/s，貼著頻寬上限；Triton 和 FlashInfer 差不多。
- prefill（M 大）：FlashInfer 在 M ≈ 3072–4096 之後突然變慢（`down` 在 2048–3072 之間）。

| gate_up（N=34816, K=5120） | BF16 | FP8 Triton | FP8 FlashInfer |
|---|---|---|---|
| M=1024 | 4.56 ms | 2.78 | **2.17** |
| M=2048 | 8.09 | 5.55 | **4.31** |
| M=4096 | 15.47 | **11.20** | 12.44 |
| M=8192 | 29.70 | **22.24** | 57.39 |

每個 token 的成本：BF16@8192 3.6 µs，Triton@8192 2.7 µs，FlashInfer@2048 2.1 µs。所以 E4 用 `--chunked-prefill-size 2048`，讓 prefill 的 M 留在 FlashInfer 的快區，並加一組同 chunk 的 BF16 對照。

### 5.2 serving

三組都開 FP8 KV + BF16 state。

| | ctl c8192（BF16） | ctl c2048（BF16） | **FP8 權重 c2048** | FP8 對 ctl c2048 |
|---|---|---|---|---|
| c=1 TPOT | 225 ms | 226 ms | **130 ms** | 1.74x |
| unique c=1 TTFT | 1.01 s | 1.01 s | 0.62 s | 1.63x |
| long c=1 TTFT（6144 token） | 4.63 s | 4.85 s | 2.86 s | 1.70x（~2150 tok/s） |
| unique c=64 tok/s | 97.7 | 94.8 | **142.9** | +51% |
| unique c=64 TPOT p50 | 440 ms | 482 ms | 315 ms | |
| long c=64 tok/s | 24.4 | 23.6 | **34.0** | +44% |
| long c=64 TPOT p50 | 1432 ms | 1505 ms | 1054 ms | |
| KV | 36.2 GB | 36.9 GB | 59.6 GB（195 萬 slots） | |
| ready | 738 s | 452 s | 301 s | |
| GSM8K（n=200） | 0.915 | - | **0.930** | |

判定：**E4 過**。c=1 TPOT 130 ms（判準 ≤ 130）、prefill ~2150 tok/s（判準 ≥ 2000）、GSM8K 0.930（基準 0.925）。

跟最初的 `main-bf16` 比：c=1 4.3 → 7.5 tok/s，unique c=64 87.5 → 142.9 tok/s（+63%），long c=64 21.5 → 34.0 tok/s（+58%）。

其他觀察：

- **chunk 2048 對 BF16 權重只慢約 3%**，所以 E4 的提升幾乎都來自 FP8 權重。
- **E1 + E2 疊加的 GSM8K 是 0.915**，單獨開各是 0.935。200 題的抽樣誤差約 ±1.8 pt，FP8 權重那組（同樣兩個 flag）是 0.930，所以應該是噪音；E7 用完整 GSM8K（1319 題）確認。
- **啟動時間變短**：chunk 2048 讓 ready 從 738 s 降到 452 s，FP8 權重再降到 301 s（權重少一半）。

### 5.3 下一步

1. **修 FP8 GEMM 的選擇**（本地，寫 code + 測試）：在 sm12x 上大 M 不要選到變慢的 FlashInfer，例如 M > 2048 時切成 2048 一段交給 FlashInfer。這樣 chunk 8192 也能拿到 1.7x，不用靠 flag。
2. **E5 MTP**：FP8 checkpoint 帶了 MTP 層（`mtp.fc` 等保持 BF16），在 FP8 權重上量 num-steps 1 / 2 / 3。c=1 現在 130 ms 一步，接受長度 2 就是 ~15 tok/s。

### 5.4 FP8 GEMM 大 M 修正（rev 54b541cc7）

原因：FlashInfer 的 SM120 kernel 用固定 128×128 tile，FP8 activation（M×K byte）一超過 L2，每一條 N tile 都從 DRAM 重讀整個 A。修法：`flashinfer_mm_fp8_blockscale` 在 SM12x 上把 A 平均切成每段約半個 L2 的 row chunk（`L2/2/K` 取最接近的 128 倍數；GB10 L2 24 MiB，K=5120 時 2432 rows、K=17408 時 768 rows），逐段寫進 output，結果與一次算完 bit-for-bit 相同。

chunk 大小是掃出來的：K=5120/6144 時 1024–2432 rows 差不到 2%，3072 開始變慢，4096 以上掉下斷崖；K=17408 時 768 最快，640 慢 16%。

| M=8192 | BF16 | 修正前 FlashInfer | **修正後** |
|---|---|---|---|
| gate_up | 30.0 ms | 57.4 | **17.2** |
| down | 15.4 | 25.0 | **11.8** |
| gdn_in_qkvz | 13.6 | 26.9 | **8.3** |

修正後 6 種 shape、M=1024–8192 的 FP8 都比 BF16 快 1.26–2.07x，而且每一點都是 FlashInfer 最快。唯一變慢的是 `down` 在 M=1024：被切成兩段，1.26 → 1.56 ms。

serving（FP8 權重、chunk 8192，其他同 `e4-fp8w-c2048`）：

| | chunk 2048（E4） | **chunk 8192（修正後）** |
|---|---|---|
| c=1 TPOT | 130 ms | 130 ms |
| unique c=64 tok/s / TPOT p50 | 142.9 / 315 ms | **146.1 / 287 ms** |
| long c=1 TTFT（6144 token） | **2.86 s** | 3.34 s |
| long c=64 tok/s / TPOT p50 | 34.0 / 1054 ms | 34.3 / 1034 ms |
| ready | **301 s** | 512 s |

判定：**修正有效，不用再靠 `--chunked-prefill-size 2048` 繞過**，chunk 8192 的 throughput 與 2048 相同或略好。但 chunk 2048 的單一長 prompt TTFT 仍快 0.5 s，啟動也快 3.5 分鐘，原因未查（應該不是 GEMM：兩者的 GEMM 都切成相近大小的 chunk）；E7 用哪個 chunk 要看要 TTFT 還是 throughput。

部署方式：GB10 上沒有重 build image，而是在 `src-7f9340825` 的 image 上換掉 `flashinfer.py` 再 commit（兩個 rev 之間進到套件的程式只差這個檔案）；舊 image 留在 `unieinfra:gb10-dev-src-7f9340825`。

## 6. E5 結果：MTP（rev 7f9340825，2026-11-30）

FP8 權重 + chunk 2048 + FP8 KV + BF16 state（即 E4 的 FP8 那組），只量 `unique`，c=1 / 4 / 64，各跑 GSM8K 200 題。

| | base | MTP 1 步 | MTP 2 步 | MTP 3 步 |
|---|---|---|---|---|
| c=1 tok/s | 7.5 | 9.9（1.32x） | 10.3（1.37x） | **11.3（1.51x）** |
| c=1 TPOT p50 | 130 ms | 93 ms | 86 ms | 75 ms |
| c=4 tok/s | 27.4 | 31.9 | **34.1（1.24x）** | 31.9 |
| c=64 tok/s | 145.9 | 149.5 | 150.6 | 149.7 |
| c=64 TPOT p50 | 314 ms | 367 ms | 358 ms | 347 ms |
| 接受長度（bench / GSM8K） | - | 1.66 / 1.90 | 2.08 / 2.66 | 2.38 / 3.29 |
| GSM8K（n=200） | 0.935 | 0.930 | 0.920 | 0.925 |

接受長度是 server log 裡每個 request 的 `Accept_num_tokens_avg` 取平均（含 bonus token），bench 的 prompt 是 1024 token 的隨機字，GSM8K 是真實題目。

判定：**E5 不過**（判準 c=1 ≥ 1.6x，最好的 3 步是 1.51x）。差距不在接受率，在每一步變貴：

- 一步 verify 的實際成本 ≈ TPOT × 接受長度：1 / 2 / 3 步約 154 / 180 / 179 ms，比一般 decode 的 130 ms 多 24–50 ms。如果每步維持 130 ms，3 步在 bench 上應該有 2.38x，實際只拿到 63%。
- 假設（待 profile 驗證）：多出來的主要是 draft。FP8 checkpoint 的 `lm_head` 是 BF16（248k × 5120，約 2.5 GB），每個 draft 步都要讀一次，在 233 GB/s 下約 11 ms；verify 的 GDN state 處理（`_verify_state_blocks`、`_replay_commit`）是第二個嫌疑。
- c=64 本來就被 GEMM 吃滿（E4），推測解碼只多做 verify，throughput 不動，TPOT 變差；c=4 是 2 步最好。實務上 MTP 只適合低並發。
- GSM8K 0.920–0.930，在 200 題 ±1.8 pt 的誤差內。

另外：`run.sh` 原本從最後一行 `KV Cache is allocated` 讀 KV 大小，開 MTP 時那行是 draft 的 pool，報成 3.2 GB。已改成讀啟動時的 memory summary（target + draft 一共約 55 GB，比 base 少 5 GB；draft 權重只佔 0.44 GB，其餘應該是 verify 的 CUDA graph 與 state，未細查）。

### 6.1 MTP 3 步的 profile（nsys，c=1，rev 54b541cc7 的 image，2026-12-01）

設定同 `e5-mtp3`。錄到 15 步，每步 178–181 ms，很穩定：

| 每步 | 時間 | 次數 |
|---|---|---|
| FP8 GEMM（verify 的 64 層 + draft 層，M=4） | 118 ms | 268 |
| **draft `lm_head`（cuBLAS `gemvx`，M=1，BF16 248320×5120）** | **45 ms（3 × 15 ms）** | 3 |
| verify `lm_head`（cutlass wmma，M=4） | 11 ms | 1 |
| 其他 BF16 小 GEMM（`in_proj_a/b` 等） | 9.5 ms | 51 |
| GDN / state commit / attention / 其他 | ~4 ms | |

- **假設成立**：比一般 decode（130 ms）多出的 ~49 ms，有 45 ms 是 draft 的 `lm_head`。draft 和 target 共用 BF16 的 `lm_head`（`set_embed_and_head`），每個 draft 步都讀一次 2.54 GB。
- cuBLAS 的 M=1 `gemvx` 只跑 170 GB/s（2.54 GB / 15 ms），同一個 weight 在 verify 用 wmma（M=4）是 11 ms、233 GB/s。
- verify 本身幾乎不比 decode 貴：M=4 的 FP8 GEMM 118 ms，與 M=1 的權重讀取量相同；GDN 的 verify / commit 合計不到 2 ms。
- `--speculative-draft-model-quantization fp8_weight_only` 幫不上：它只量化 MLP 與 attention 輸出投影，而且 draft 的 head 是從 target 換進來的 BF16 tensor。TokenSpeed 也沒有縮小 draft 詞表的選項（`get_hot_token_id` 回傳 None，沒有呼叫端）。

估算（bench 接受長度 2.38）：

| draft `lm_head` | 每步 | c=1 TPOT | 對 base 130 ms |
|---|---|---|---|
| 現在（BF16 gemv，3 × 15 ms） | 179 ms | 75 ms | 1.73x |
| BF16 但走 233 GB/s 的 kernel（3 × 11 ms） | ~167 ms | ~70 ms | 1.86x |
| draft 專用 FP8 head（per-row scale，3 × ~5.5 ms） | ~150 ms | ~63 ms | 2.06x |
| draft 只看高頻詞表（例如 32k，3 × ~1 ms） | ~137 ms | ~58 ms | 2.25x（接受率會降） |

### 6.2 修法的選擇

draft 專用 FP8 `lm_head`。原本打算用 `mv_fp8_weight`（per-row scale GEMV），但它在 NVIDIA 上只有 torch 參考實作（先升成 FP32 再算），所以改用 128×128 block FP8，走 FP8 權重本來就在用的 FlashInfer block-scale GEMM（M ≤ 256 時 210–240 GB/s，見 §5.1）。

實作（rev 8079924ea）：`--speculative-draft-lm-head-quantization fp8`。共用 head 時，`Fp8DraftLMHead` 把 target 的 BF16 head 量化一次交給 draft；verify 仍用 BF16 head，輸出分佈不變，只有接受率會受影響。

### 6.3 E5b：MTP 3 步 + FP8 draft head

| | base | MTP 3 步（BF16 head） | **MTP 3 步（FP8 draft head）** |
|---|---|---|---|
| c=1 tok/s | 7.5 | 11.3（1.51x） | **13.4（1.79x）** |
| c=1 TPOT p50 | 130 ms | 75 ms | **59 ms** |
| c=4 tok/s | 27.4 | 31.9 | **46.1（1.68x）** |
| c=64 tok/s | 145.9 | 149.7 | **157.1（+8%）** |
| 接受長度（bench / GSM8K） | - | 2.38 / 3.29 | 2.42 / 3.28 |
| 每步（TPOT × 接受長度） | 130 ms | ~179 ms | ~143 ms |
| draft 權重 / KV | - / 60.2 GB | 0.44 / 54.9 GB | 1.63 / 53.3 GB |
| GSM8K（n=200） | 0.935 | 0.925 | 0.925 |

判定：**E5 過**（c=1 1.79x，判準 1.6x）。接受長度沒有變，FP8 head 只拿掉了 draft 的讀取成本：每步從 ~179 ms 降到 ~143 ms，比估算的 150 ms 還好（block FP8 GEMM 比 per-row GEMV 估算的頻寬高）。c=4 也從 1.16x 變 1.68x；c=64 小幅提升。代價是 draft 多 1.2 GB，KV 少同樣大小。

剩下比一般 decode 多的 ~13 ms，主要是 3 次 FP8 head（約 3 × 3–4 ms）與 draft 層本身；再往下要縮小 draft 詞表，接受率會受影響，先不做。
2. ~~FP8 GEMM 大 M 修正~~：完成，見 §5.4。

## 7. E7 結果：全部疊加（rev 8079924ea，2026-12-01）

開啟：FP8 權重（含 §5.4 的 GEMM 修正）、FP8 KV、BF16 GDN state、MTP 3 步 + FP8 draft head；chunk 2048。完整 bench（`unique` / `shared` / `long` × c=1/4/16/64）與完整 GSM8K。對照 `main-bf16`（同樣的 bench）。

| | main-bf16 tok/s | **E7 tok/s** | 倍數 | TTFT p50 | TPOT p50 |
|---|---|---|---|---|---|
| unique c=1 | 4.3 | **14.9** | 3.44x | 1.02 → 0.68 s | 224 → 62 ms |
| unique c=4 | 15.6 | **43.2** | 2.76x | 2.98 → 0.89 s | 232 → 70 ms |
| unique c=16 | 47.4 | **92.2** | 1.94x | 6.67 → 1.26 s | 278 → 129 ms |
| unique c=64 | 87.5 | **159.4** | 1.82x | 28.24 → 2.28 s | 544 → 320 ms |
| shared c=1 | 4.4 | **13.7** | 3.12x | 0.54 → 0.37 s | 225 → 64 ms |
| shared c=4 | 16.1 | **48.5** | 3.01x | 1.11 → 0.59 s | 241 → 70 ms |
| shared c=16 | 55.7 | **138.9** | 2.50x | 3.26 → 0.65 s | 256 → 92 ms |
| shared c=64 | 141.8 | **281.0** | 1.98x | 10.34 → 0.96 s | 388 → 177 ms |
| long c=1 | 3.8 | **10.2** | 2.66x | 4.72 → 3.35 s | 226 → 65 ms |
| long c=4 | 9.3 | **21.2** | 2.27x | 17.11 → 3.63 s | 304 → 126 ms |
| long c=16 | 16.9 | **31.6** | 1.87x | 46.66 → 6.60 s | 584 → 397 ms |
| long c=64 | 21.5 | **35.5** | 1.65x | 136.87 → 12.81 s | 1762 → 1467 ms |

GSM8K：**0.9227**（1319 題全跑，±0.7 pt）；200 題的基準是 0.925。KV 53.3 GB（164 萬 slots，基準 33.9 GB / 55 萬）；啟動 316 s（基準 769 s）。

對照 §1 的組合目標：

| 目標 | 結果 |
|---|---|
| c=1 單流 ≥ 15 tok/s | unique 14.9、shared 13.7、long 10.2：**差一點**（unique 差 0.1） |
| unique c=64 ≥ 1.8x | **1.82x**，過 |
| GSM8K ≥ 0.90 | **0.9227**，過 |

觀察：

- **12 個點全部變快**，throughput 1.65–3.44x，TTFT 與 TPOT 也都下降。低併發受益最大（MTP 加上 FP8 權重的頻寬減半），高併發受 GEMM 算力限制，主要靠 FP8 權重。
- **H4（mixed batch）沒過，目標仍然接近達成**：拿掉 decode 等 prefill 的停頓不是必要條件。
- **TTFT 大幅下降**（unique c=64 28.2 → 2.3 s，long c=64 137 → 12.8 s）。E5 已經看到開 MTP 後 c=64 的 TTFT 從 16 s 降到 2 s、TPOT 略升，排程在推測解碼下的行為不同，原因未細查。
- **long c=1 TTFT 3.35 s**，比 E4（只開 FP8 權重）的 2.86 s 慢：prefill 時 draft 也要跑一次。
- E1 + E2 疊加時 200 題的 0.915 確定是抽樣誤差：完整 1319 題是 0.9227。

### 7.1 還沒做的

1. **E6 NVFP4**：先確認 sm_121 上有沒有可用的 FP4 GEMM。c=1 再降一半的權重讀取，可能把單流推過 15 tok/s。
2. **chunk 2048 vs 8192**：chunk 8192 的 long c=1 TTFT 多 0.5 s、啟動多 3.5 分鐘，原因未查（§5.4）。
3. **乾淨 build 驗證**：GB10 上的 image 是在 `src-7f9340825` 上換掉改過的檔案，不是從 source 完整 build；要上線前應該完整 build 一次重跑。

## 8. TS vs vLLM（計劃，2026-12-09）

目的：在同一台 GB10、同一份 benchmark 下，比 TokenSpeed 和 vLLM 各自最好的設定。

### 8.1 怎麼保證 benchmark 一樣

`run.sh window` 加了 `GB10_ENGINE=vllm`：只把 server 換成 `vllm serve`，其他共用。

- 壓測：同一個 `vllm bench serve`（`vllm/vllm-openai:nightly-aarch64`），`--seed 0`（等於之前的預設，所以和舊結果的 prompt 相同），unique / shared / long × c=1/4/16/64，輸出 128 token，`--ignore-eos`。
- 準確度：同一個 evalscope GSM8K，完整 1319 題（`GB10_EVAL_LIMIT=1319`），temperature 0。
- 限制：`--gpu-memory-utilization 0.82`、max-model-len 8192、64 併發、prefill chunk 與 TS 相同、prefix cache 開。
- vLLM 版本：用壓測 image 裡的 nightly，`metrics.json` 記下 `vllm --version`。
- 每次跑前確認 GPU 沒有其他 process、清 page cache；四組在同一天連續跑。

### 8.2 要跑的四組

| run | 引擎 | 模型 | 設定 |
|---|---|---|---|
| V0 | vLLM | Qwen3.8-27B（BF16） | `VLLM_SERVE_ARGS` 預設（chunk 8192），對照 `main-bf16` |
| V1 | vLLM | Qwen3.8-27B-FP8 | + `--max-num-batched-tokens 2048 --kv-cache-dtype fp8 --speculative-config '{"method":"mtp","num_speculative_tokens":3}'`，GDN state 與 TS 一樣用 BF16 |
| T0 | TS | Qwen3.8-27B（BF16） | `main-bf16` 的參數，從 source 完整 build |
| T1 | TS | Qwen3.8-27B-FP8 | E7 的參數，從 source 完整 build（同時完成 §7.1 的第 3 項） |

V1 的參數名稱（MTP 的 `method`、GDN state dtype 的參數）在 GB10 上用 `vllm serve --help` 確認後再跑。V1 是 vLLM 能開的最佳設定：比的是兩邊各自最好，不是 TS 優化版對 vLLM 預設。

### 8.3 之後（看 8.2 的結果決定順序）

1. MTP 步數 2 / 4 / 5：FP8 draft head 讓多猜一步變便宜，可能讓 c=1 過 15 tok/s。
2. E6 NVFP4：先確認 sm_121 的 FP4 GEMM 和 checkpoint。
3. 開 MTP 後 c=64 TPOT 變高的原因。
4. vLLM 贏的情境：profile 找差距。
