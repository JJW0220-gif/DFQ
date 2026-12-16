#!/usr/bin/env python3
import csv
import statistics
import sys
from pathlib import Path

from summarize_three_factor import VERSIONS, reduction


def load(out):
    with (out / "graph-results.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    with (out / "samples.csv").open(newline="") as file:
        samples = {(r["graph"], r["version"], r["seed"]): r["fingerprint"]
                   for r in csv.DictReader(file)}
    if len(rows) != 58 or len(samples) != 58 * 8 * 100:
        raise ValueError(f"{out}: incomplete results")
    return rows, samples


def render(first, second):
    a, af = load(first)
    b, bf = load(second)
    if af != bf or [r["graph"] for r in a] != [r["graph"] for r in b]:
        raise ValueError("cross-batch graph or permutation mismatch")
    for r, s in zip(a, b):
        if any(r[k] != s[k] for k in ("graph", "group", "input", "vertices", "edges",
                                      "source", "max_degree", "reachable", "distance")):
            raise ValueError(f"{r['graph']}: cross-batch metadata mismatch")
    lines = ["## 結果", "",
             f"第一批資料：[{first.name}](./{first.as_posix()}/)；"
             f"第二批資料：[{second.name}](./{second.as_posix()}/)。"
             "每批 58 圖 × 8 組 × 100 次，均通過 CPU BFS 驗證；"
             "同圖各組 GPU 與排列一致，兩批對應排列指紋亦一致。", "",
             "### 八組 kernel 時間", "",
             "單位 ms，每格是 100 次算術平均；最後一欄為完整組合相對 Base 的時間降低。"
             "正值較快，負值較慢。兩批重用相同 100 個排列。", ""]
    for group, title in ((True, "八個原始測資"), (False, "50 張合成圖")):
        lines += [f"#### {title}", "",
                  "| 圖 | 批次 | Base | A | F | K | A+F | A+K | F+K | A+F+K | 全部相對 Base |",
                  "| --- | ---: |" + " ---: |" * 9]
        for r, s in zip(a, b):
            if (r["group"] == "dataset") != group:
                continue
            for batch, row in ((1, r), (2, s)):
                lines.append(f"| {row['graph']} | {batch} | " +
                             " | ".join(f"{float(row[v]):.6f}" for v in VERSIONS) +
                             f" | {float(row['all_pct']):+.2f}% |")
        lines.append("")
    lines += ["### 各組相對 Base 的時間降低", "",
              "每個數值為同一批、同一張圖的完整 kernel 時間變化百分比；負值表示變慢。", "",
              "| 圖 | 批次 | A | F | K | A+F | A+K | F+K | A+F+K |",
              "| --- | ---: |" + " ---: |" * 7]
    for r, s in zip(a, b):
        for batch, row in ((1, r), (2, s)):
            lines.append(f"| {row['graph']} | {batch} | " +
                         " | ".join(f"{float(row[v + '_pct']):+.2f}%" for v in VERSIONS[1:]) + " |")
    lines.append("")
    lines += ["### 各方法單獨效果與完整組合的增量效果", "",
              "每個儲存格為「第一批 / 第二批」時間降低百分比。單獨效果以 Base 為基準；"
              "增量效果以另外兩種方法同時啟用的版本為基準。正值較快，負值較慢。", "",
              "| 圖 | A 單獨 | A 增量 | F 單獨 | F 增量 | K 單獨 | K 增量 |",
              "| --- |" + " ---: |" * 6]
    for r, s in zip(a, b):
        values = [f"{float(r[key]):+.2f}% / {float(s[key]):+.2f}%"
                  for key in ("scan_alone_pct", "scan_on_others_pct", "fast_alone_pct",
                              "fast_on_others_pct", "level_alone_pct", "level_on_others_pct")]
        lines.append(f"| {r['graph']} | " + " | ".join(values) + " |")
    lines += ["", "### 摘要", "",
              "下表顯示逐圖時間降低百分比的中位數及時間較低的圖數，兩批各自計算；"
              "每張圖權重相同，並非總工作量加權的加速比。", "",
              "| 圖集合 | 批次 | 組合 | 中位數降低 | 較快圖數 |",
              "| --- | ---: | --- | ---: | ---: |"]
    for group, title in ((True, "原始測資"), (False, "50 圖")):
        for batch, rows in ((1, a), (2, b)):
            selected = [r for r in rows if (r["group"] == "dataset") == group]
            for v, label in (("scan", "A"), ("fast", "F"), ("level", "K"), ("all", "A+F+K")):
                values = [reduction(float(r["base"]), float(r[v])) for r in selected]
                lines.append(f"| {title} | {batch} | {label} | {statistics.median(values):+.2f}% | "
                             f"{sum(x > 0 for x in values)}/{len(values)} |")
    lines += ["", "僅兩批作業、相同排列且逐版本連續執行；小幅差異及首次執行開銷不應視為"
              "確定效果。Graph fast path 因子包含 edge splitting；無高出度點時的微小時間差"
              "也可能來自編譯配置或量測波動，不代表切分產生收益。完整逐次資料及每組相對 "
              "Base 的百分比見各結果目錄的 `samples.csv` 與 `graph-results.csv`。", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 5) or (len(sys.argv) == 5 and sys.argv[3] != "--update"):
        raise SystemExit("usage: render_three_factor.py FIRST_RESULTS SECOND_RESULTS [--update RECORD]")
    text = render(Path(sys.argv[1]), Path(sys.argv[2]))
    if len(sys.argv) == 5:
        target = Path(sys.argv[4])
        prefix, marker, old_results = target.read_text().partition("## 結果\n")
        if not marker:
            raise ValueError(f"{target}: missing result section")
        _, suffix_marker, suffix = old_results.partition("## 分析與驗證\n")
        target.write_text(prefix + text + ("\n" + suffix_marker + suffix if suffix_marker else ""))
    else:
        print(text)
