# 論文大綱：GPU BFS Frontier Processing Optimization

## 研究核心

本研究以 Decentralized Frontier Queue（DFQ）為基礎，探討 GPU BFS 中 Frontier Processing 的效能改善空間，提出三種最佳化方法：

- **A — Adaptive Scanning：** 改善 Vertex-level workload distribution。
- **F — Edge Splitting：** 改善 Edge-level workload distribution。
- **K — Known Level：** 利用已知 BFS level，減少不必要的 distance memory access。

透過合成圖與真實資料集，評估三種方法個別及組合使用時的效能，並分析相較於原始 DFQ 的整體加速幅度。

---

## 1. Introduction

**目的：介紹研究背景、問題與主要貢獻。**

1. GPU BFS 的重要性與平行化挑戰。
2. DFQ 的設計理念：透過 Decentralized Frontier Queue 降低 Queue Contention。
3. DFQ 在 Frontier Processing 上仍有改善空間。
4. 本研究提出三種最佳化方法：
   - Adaptive Scanning
   - Edge Splitting
   - Known Level
5. 研究貢獻與實驗成果概述。

## 2. Background and Motivation

**目的：介紹 DFQ 架構，說明最佳化的動機。**

### 2.1 GPU Breadth-First Search
- BFS 的基本運作方式。
- Level-synchronous BFS。
- Frontier 的產生與處理。

### 2.2 Decentralized Frontier Queue
- DFQ 的架構與運作方式。
- Decentralized Queue 如何降低 Queue Contention。
- Frontier Processing 的執行流程。

### 2.3 Frontier Workload Imbalance
- Vertex-level workload imbalance。
- Edge-level workload imbalance。
- 不同 vertex degree distribution 對 CTA 工作量的影響。

### 2.4 Synthetic Graph Motivation
- 五種圖形家族。
- 十種圖形規模，共 50 張合成圖。
- 透過不同圖形結構觀察 GPU BFS 的效能差異。
- 建立三種最佳化方法的設計動機。

## 3. Optimization Design

**目的：介紹三種最佳化方法的設計、實作與預期效果。**

### 3.1 Adaptive Scanning (A)
- 原始 frontier scanning 的問題。
- Adaptive Scanning 的設計。
- 工作分配方式與實作細節。
- 預期改善的 Vertex-level workload。

### 3.2 Edge Splitting (F)
- 高 degree vertex 造成的 Edge-level workload imbalance。
- 高 degree vertex 的辨識方式。
- Adjacency list splitting。
- 多個 CTA 平行處理同一 vertex 的 edges。
- 額外工作列表與同步成本。

### 3.3 Known Level (K)
- Level-synchronous BFS 已知目前的 BFS level。
- 利用目前 level `iter`，直接將新發現的 vertex distance 設為 `iter + 1`。
- 避免額外讀取 source vertex distance。
- 減少不必要的 memory access 與計算。

### 3.4 Combined Optimizations
- A、F、K 的組合方式。
- 各最佳化的執行流程與整合方式。
- 八種實驗版本的定義。

## 4. Experimental Setup

**目的：確保實驗設計、測試條件與效能量測方式清楚且可重現。**

### 4.1 Hardware and Software Environment
- NVIDIA RTX 5090。
- CUDA 13.4、Driver 595.112.07。
- 82 CTA × 1024 threads。
- Queue Capacity 2048。

### 4.2 Datasets
- 50 張合成圖：五種圖形家族、十種規模。
- 八個原始資料集：
  - amazon0302
  - appu
  - com-lj
  - com-orkut
  - Graph500-scale18-ef16
  - soc-catster
  - web-BerkStan
  - web-Google

### 4.3 Experimental Variants

| 版本 | 說明 |
|---|---|
| Base | 原始 DFQ |
| A | Adaptive Scanning |
| F | Edge Splitting |
| K | Known Level |
| A+F | Adaptive Scanning + Edge Splitting |
| A+K | Adaptive Scanning + Known Level |
| F+K | Edge Splitting + Known Level |
| A+F+K | 三種最佳化全部啟用 |

### 4.4 Experimental Methodology
- 使用各 CSR 檔記錄的 source vertex。
- 每張圖的八個版本使用 seed 1–100 進行頂點重排。
- 保留原始 source 的對應關係。
- 每個版本在同一 Slurm GPU allocation 內執行。
- 兩批測試改變版本執行順序，但重用相同 seeds。
- 使用 CPU BFS 驗證結果，包含不可達點的距離。

### 4.5 Performance Measurement
- 使用 CUDA event 量測完整 BFS kernel。
- 包含首次執行。
- 不包含圖載入、重排、CPU 驗證與圖級最大度數檢查。
- 每組平均 100 次執行。
- 兩批測試不是 200 個獨立排列，也不是兩個獨立 GPU allocation。

## 5. Results on Synthetic Graphs

**目的：分析不同圖形結構下的效能改善，驗證最佳化方法的效果。**

### 5.1 Overall Performance Across Synthetic Graphs
- 50 張合成圖的整體效能。
- 不同圖形家族與規模的效能差異。

### 5.2 Adaptive Scanning Results
- 不同 vertex distribution 下的表現。
- Adaptive Scanning 對 Vertex-level workload 的改善。

### 5.3 Edge Splitting Results
- 不同 degree distribution 下的表現。
- 高 degree vertex 的分割效果。
- Star、Hub 等圖形的效能改善。

### 5.4 Known Level Results
- Known Level 在不同圖形上的效能表現。
- 減少 distance memory access 對執行時間的影響。

### 5.5 Combined Optimization Results
- A、F、K 組合後的效能。
- 比較個別最佳化與組合版本。
- 分析不同圖形結構下的整體效能改善。

## 6. Results on Real-world Graphs

**目的：驗證三種最佳化在真實資料集上的效果，並呈現主要效能成果。**

### 6.1 Individual Optimization Results
- Base、A、F、K 的效能比較。
- 分析各方法相較於 Base 的改善幅度。
- 比較兩批測試的結果一致性。

### 6.2 Combined Optimization Results
- A+F、A+K、F+K、A+F+K 的效能比較。
- 分析不同組合的改善幅度。
- 比較組合版本與原始 DFQ 的執行時間。

### 6.3 Overall Performance Improvement
- 八個真實資料集的整體效能比較。
- 各資料集的最佳化版本。
- A+F+K 相較於 Base 的加速幅度。
- 使用 Geometric Mean Speedup 呈現整體效能改善。

## 7. Discussion

**目的：統整實驗結果，討論最佳化方法的效果與研究限制。**

### 7.1 Effectiveness of Individual Optimizations
- A、F、K 分別改善的執行成本。
- 不同圖形結構下的效能差異。

### 7.2 Effectiveness of Combined Optimizations
- 組合最佳化的整體效能。
- 不同組合對不同資料集的改善幅度。
- 最佳化之間可能的互補性。

### 7.3 Performance Characteristics Across Graph Structures
- Graph size 與 degree distribution 的影響。
- Vertex-level 與 edge-level workload 的關係。
- 不同圖形對最佳化方法的適用性。

### 7.4 Limitations and Future Work
- 目前測試環境與資料集的限制。
- 尚未透過完整 profiler 證實的底層效能機制。
- 未來可進一步發展動態最佳化選擇策略。

---

## 論文主軸的一句話

本研究針對 Decentralized Frontier Queue-based GPU BFS，提出 Adaptive Scanning、Edge Splitting 與 Known Level 三種最佳化方法，從工作負載分配與執行成本兩個層面改善 Frontier Processing，並透過合成圖與真實資料集，評估個別及組合最佳化所帶來的效能提升。
