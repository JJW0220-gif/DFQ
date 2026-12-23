# DFQ CUDA BFS 操作指南

本文件說明如何準備資料、編譯與執行 BFS、使用實驗腳本，以及目前加入的實驗性程式改動。原本的 README 已完整保留為 [data.md](./data.md)；資料集來源、CSR 重建指令和歷史實驗細節請參閱該文件及 [result.md](./result.md)、[record.md](./record.md)。

## 1. 環境需求

- NVIDIA GPU、相容的 CUDA Toolkit／`nvcc`。
- 執行單一 BFS 需要 GPU 支援 cooperative launch，並能同時執行程式要求的 82 個 CTA（每 CTA 1024 threads）；否則 kernel launch 可能失敗。
- benchmark 腳本會使用 Slurm 的 `srun`，並要求 `nvidia` partition 和一張 GPU。非 Slurm 環境可編譯、執行單一 BFS，但不能直接執行這些 GPU benchmark 腳本。
- repository 根目錄下的 `datasets/csr/` 必須有對應輸入。大型資料集未納入 Git；取得來源及重建 CSR 的指令見 [data.md](./data.md)。

```sh
nvcc --version
ls datasets/csr
```

## 2. 編譯與執行單次 BFS

六個實作目錄各自包含 `bfs.cu` 和 `bfs` 執行檔：

| 目錄 | 實作 |
| --- | --- |
| `base/` | BASE |
| `base_dynamic/` | 動態版 BASE |
| `dfq_g_2048/` | DFQ-G |
| `dfq_g_2048_dynamic/` | 動態版 DFQ-G |
| `dfq_s_2048/` | DFQ-S |
| `dfq_s_2048_dynamic/` | 動態版 DFQ-S |

從 repository 根目錄執行。此工作環境的 `nvcc` 不在預設 `PATH`，所以使用實際安裝路徑 `/usr/local/cuda/bin/nvcc`；其他環境可用 `NVCC=/your/cuda/bin/nvcc` 指定。編譯輸出先放在 `/tmp`，避免編譯失敗時誤跑 repository 裡舊的 `bfs` 執行檔。GPU 工作使用本機 Slurm `nvidia` partition：

```sh
${NVCC:-/usr/local/cuda/bin/nvcc} -O3 -std=c++17 -arch=sm_120 \
  dfq_s_2048/bfs.cu -o /tmp/dfq_s_2048_bfs &&
srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
  /tmp/dfq_s_2048_bfs datasets/csr/graph500-scale18-ef16.txt
```

`sm_120` 是 RTX 5090 的 target；其他 GPU 請改成相符的 `-arch`，例如 RTX 3090 使用 `sm_86`。不加實驗編譯旗標時，使用原始 DFQ-S 行為。程式會執行 CPU BFS 作為正確性參考，並輸出 GPU 結果與時間。

### 本機硬體實測

已在本環境以 `/usr/local/cuda/bin/nvcc` 編譯，並透過 Slurm GPU allocation 實際執行上述流程。CUDA 查詢到的 GPU 為 **NVIDIA GeForce RTX 5090**，driver `595.112.07`：

- 原始 DFQ-S + `graph500-scale18-ef16.txt`：`Dist = 4`、`Touch = 173923 / 262144`、`Error = 0`。
- A+F+K + `appu.txt`：`Dist = 3`、`Touch = 14000 / 14000`、`Error = 0`；此圖的全圖最大出度低於 2048，因此 F 選用不含 splitting 的 fast path。

先前若執行 `nvcc ...` 顯示 `Command 'nvcc' not found`，代表沒有編譯成功；shell 仍可能繼續執行下一行的舊 binary。上面的指令指定實際 `nvcc` 路徑，將輸出放到 `/tmp`，並用 `&&` 確保編譯成功後才執行，避免誤跑 repository 裡過期的執行檔。GPU 執行透過 `srun` 取得裝置；只在已確認有可用 GPU allocation 時，才直接執行 binary。

常用執行環境變數：

```sh
srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
  env DFQ_SHUFFLE=1 DFQ_REPEAT=100 /tmp/dfq_s_2048_bfs datasets/csr/appu.txt
```

- `DFQ_SHUFFLE=1`：每次試驗重新排列頂點編號，保留 source 對應關係。
- `DFQ_REPEAT=100`：執行 100 次；程式輸出平均時間和每次 CPU BFS 比對結果。
- source 對照實驗的 `DFQ_SOURCE=<vertex-id>` 僅由以 `DFQ_BENCH_SOURCE` 編譯的測試程式支援，要求 source ID 在圖的頂點範圍內。

## 3. 編譯實驗功能

以下實驗功能以編譯旗標選擇，預設關閉。A、F、K 的實際程式位置及用途如下：

| 名稱 | 編譯旗標 | 程式位置 | 做的事 |
| --- | --- | --- | --- |
| A — Adaptive Scanning | `-DDFQ_ADAPTIVE_SCAN` | [dfq_s_2048/bfs.cu](./dfq_s_2048/bfs.cu) 的 BFS 掃描迴圈；範圍計算在 [tools/dfq_balanced_scan.cuh](./tools/dfq_balanced_scan.cuh) | 頂點數不超過 `82 × 1024 = 83,968` 時，平均分配連續掃描範圍給各 CTA；更大的圖沿用原始掃描分配。改善掃描頂點分配，不保證 frontier 或邊數也平均。 |
| Tail-aware balanced scan（實驗模式） | `-DDFQ_BALANCED_SCAN` | 同一掃描迴圈與 [tools/dfq_balanced_scan.cuh](./tools/dfq_balanced_scan.cuh) | 對所有圖大小都將完整 vertex range 平均切給 CTA；包含大於 83,968 的圖。這是既有掃描模式，不改變 A 的門檻行為；50 圖 load profile 見 `tools/benchmark_tail_aware_imbalance.sh`，八資料集 scan timing 可執行 `bash tools/benchmark_warp_datasets.sh --all-scan-modes`。 |
| F — Graph Fast Path + Rotating Edge Splitting | `-DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE -DDFQ_EDGE_FASTPATH` | [dfq_s_2048/bfs.cu](./dfq_s_2048/bfs.cu) 的 CSR 出度統計、kernel dispatch 和高出度鄰居處理 | 全圖最大出度低於 2048 時選擇不含 splitting 的 kernel；否則把當層出度至少 2048 的 frontier 頂點列入清單，由多個 CTA 分塊處理其既有 CSR 鄰居。不同高出度頂點輪換起始 CTA。 |
| K — Known Level | `-DDFQ_KNOWN_LEVEL` | 同一檔案中的 `VISIT_tiled` 及 edge-splitting visiting 路徑 | 利用目前 BFS 迭代層 `iter`，將新發現頂點距離設為 `iter + 1`，不必再讀取 frontier 頂點距離後加一；不需要預先提供整張圖的最大 BFS 深度。 |

F 是「輪換式 edge splitting＋圖級 fast path」的**複合因子**，不是 fast path 單獨效果。F 的 splitting 門檻 2048 是出度門檻；它和 queue 容量 2048 是不同設定。這組 A/F/K 實驗的 shared queue 預設仍為 2048，沒有啟用 4096 queue。另一個 `DFQ_EDGE_LEVEL_ADAPTIVE` 是逐層判斷切分的獨立實驗，不屬於上述 F。

例如編譯並在 GPU 上執行 A+F+K：

```sh
${NVCC:-/usr/local/cuda/bin/nvcc} -O3 -std=c++17 -arch=sm_120 \
  -DDFQ_ADAPTIVE_SCAN \
  -DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE -DDFQ_EDGE_FASTPATH \
  -DDFQ_KNOWN_LEVEL \
  dfq_s_2048/bfs.cu -o /tmp/dfq_s_2048_bfs_afk &&
srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
  /tmp/dfq_s_2048_bfs_afk datasets/csr/appu.txt
```

## 4. 主要實驗腳本

請在 repository 根目錄執行。benchmark 腳本通常會自行編譯實驗版本、提交 Slurm GPU 工作、比對 CPU BFS，並把執行檔、logs、CSV、checksum 和摘要放進 Git 忽略的 `results/` 子目錄。

| 腳本 | 用途 |
| --- | --- |
| `tools/run_reshuffle.sh` | 編譯 BASE、DFQ-G、DFQ-S，對八個資料集做每次重新排列的基準比較；結果以 `tools/summarize_reshuffle.py RESULTS_DIR` 驗證／摘要。 |
| `tools/benchmark_warp_scan.sh` | 在 appu 上比較原始、warp-striped 和 balanced scan；包含額外資料集正確性檢查及插樁。 |
| `tools/benchmark_warp_datasets.sh` | 在八個原始資料集比較掃描模式；加 `--all-scan-modes` 執行全部掃描版本。 |
| `tools/benchmark_aggregate_s.sh --ablation` | 舊的 DFQ-S 消融：Adaptive Scanning、4096 queue、Known Level 三因子的八種組合。這**不是** A/F/K 的消融。 |
| `tools/benchmark_edge_skew.sh OFFSET` | 在受控合成圖測試 fixed／rotating edge splitting。 |
| `tools/benchmark_edge_crosscheck.sh OFFSET` | 受控 star、appu 等圖的 splitting 交叉驗證。 |
| `tools/benchmark_edge_datasets.sh OFFSET` | 在八個原始測資比較 edge splitting 版本。 |
| `tools/benchmark_adaptive_edge.sh datasets OFFSET` | 在八個原始測資測試 adaptive edge-splitting 版本。 |
| `tools/benchmark_adaptive_edge.sh sources OFFSET` | 在 Graph500、soc-catster 使用最大度數、中位數及隨機 sources 測試，並收集逐層插樁資料。 |
| `tools/benchmark_synthetic_scans.sh OFFSET` | 對 50 張合成圖測量掃描版本；需先準備研究用合成圖 corpus。 |
| `tools/benchmark_three_factor.sh OFFSET` | 在八個原始測資及 50 張合成圖測試 A/F/K 全部八種組合。 |
| `tools/benchmark_bfk.sh OFFSET` | 在八個原始測資及 50 張合成圖測試 B/F/K 八組消融，並在同批次比較 A+F+K。 |
| `tools/benchmark_afk_imbalance.sh [RESULTS_DIR]` | 在 50 張合成圖比較 Base 與 A+F+K 的 GPU per-CTA 邊工作量；需有 RTX 5090／Slurm GPU 和既有合成圖 corpus。 |
| `tools/benchmark_tail_aware_imbalance.sh [RESULTS_DIR]` | 在 50 張合成圖比較 Base、A、全範圍 balanced scan、AFK 與 balanced+F+K 的 GPU per-CTA 邊工作量。 |
| `tools/benchmark_three_factor_repeat.sh 2` | 使用第一批保存的執行檔，以另一個順序重測八個原始測資；需保留 `results/three-factor-20261215-141343/`。 |

`OFFSET` 用來輪換同一批版本的執行順序，不代表新增不同資料排列。常用操作：

```sh
# A/F/K 八組消融，涵蓋八個真實測資及 50 張合成圖
bash tools/benchmark_three_factor.sh 0
bash tools/benchmark_three_factor.sh 4

# B/F/K 八組消融，並在同一批次加入 A+F+K 對照
bash tools/benchmark_bfk.sh 0

# 比較 Base 與 A+F+K 在 50 張合成圖上的 GPU CTA 邊工作量
bash tools/benchmark_afk_imbalance.sh results/afk-imbalance-new
# 若批次中斷，保留已完成圖並續跑
bash tools/benchmark_afk_imbalance.sh --resume results/afk-imbalance-new

# 評估全 vertex range 平均切分是否改善 50 圖的 CTA 負載
bash tools/benchmark_tail_aware_imbalance.sh results/tail-aware-imbalance-new
# 若 batch 中斷，保留已完成圖並續跑
bash tools/benchmark_tail_aware_imbalance.sh --resume results/tail-aware-imbalance-new

# 對既有第一批執行檔重測八個真實測資
bash tools/benchmark_three_factor_repeat.sh 2

# 彙整／重新驗證結果（把路徑替換成腳本輸出的 RESULTS_DIR）
python3 tools/summarize_three_factor.py summarize RESULTS_DIR
python3 tools/summarize_three_factor_repeat.py RESULTS_DIR results/three-factor-20261215-141343
```

A/F/K 三因子腳本要求八個 `datasets/csr/*.txt` 輸入，以及位於 `results/load-imbalance-20261215/` 的 50 張合成圖和 `graph-summary.csv`；合成圖生成方式見 [load-imbalance-study.md](./load-imbalance-study.md)。其他腳本的資料前置條件和完整重現指令，保留在 [data.md](./data.md)。

常用摘要器的結果驗證測試：

```sh
python3 tools/test_summarize_three_factor.py
python3 tools/test_summarize_bfk.py
python3 tools/test_summarize_adaptive_edge.py
python3 tools/test_edge_skew.py
python3 tools/test_summarize_afk_imbalance.py
python3 tools/test_summarize_tail_aware_imbalance.py
```

## 5. 這個專案加入了哪些改動

- 在 DFQ-S 中加入可由編譯旗標選用的 **Adaptive Scanning**、**rotating Edge Splitting／Graph Fast Path**、**Known Level**，保留不加旗標時的原始掃描與 BFS 路徑。
- 加入其他掃描排程實驗（warp-striped、balanced）、queue 容量和 frontier/edge 工作量插樁；個別實驗模式不可任意混用，程式有編譯期檢查。
- 新增 benchmark、彙整及測試腳本，用相同排列比較版本，記錄 GPU identity、輸入／source checksum、逐次時間，並以 CPU BFS 驗證結果。
- 新增 50 張合成圖的 load-imbalance 模型、受控 edge-skew 實驗和逐層分析；模型 imbalance 指標是工作量估計，**不是 GPU utilization 或 idle time**。
- 實驗數據和大圖輸入放在 Git 忽略的 `results/`、`datasets/`；研究方法、限制及完整結果見 [result.md](./result.md)、[record.md](./record.md)、[record2.md](./record2.md)、[report.md](./report.md) 與 [load-imbalance-study.md](./load-imbalance-study.md)。

**正確性與重現限制：**CPU BFS 通過代表該次輸出與參考結果一致，不代表 kernel 已無資料競爭。原始 kernel 的 `cost`／`done` 有非原子跨執行緒存取風險；部分實驗版本另有不同同步／更新方式。CUDA sanitizer 通過也不能單獨證明無 race。GPU 型號、driver、時脈、Slurm 負載、source 和圖的生成方式都會影響結果；重現論文數據時須留意本機硬體和資料是否相同。

## 6. 文件索引

- [data.md](./data.md)：原 README 全文，含資料來源、CSR 重建及各類既有實驗腳本細節。
- [result.md](./result.md)：完整實驗結果與負面結果。
- [record.md](./record.md)：A/F/K 消融實驗方法和三批結果。
- [load-imbalance-study.md](./load-imbalance-study.md)：50 張合成圖與 CTA 不均衡指標。
- [report.md](./report.md)：Adaptive Scanning 的研究報告。
