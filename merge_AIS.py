#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd
import numpy as np

# ===== 配置 =====
DATA_ROOT = Path("./Data/AIS")                 # 下含 2024.1、2024.2、2024.3
OUTPUT_CSV = Path("./Output/AIS_Pre.csv")   # 结果文件
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

# ===== 收集并排序文件（按 YYYYMMDD 文件名自然序即可） =====
subdirs = sorted([p for p in DATA_ROOT.iterdir() if p.is_dir()])[:3]
csv_files = []
for sd in subdirs:
    csv_files.extend(sorted(sd.glob("*.csv")))
csv_files = sorted(csv_files, key=lambda p: p.stem)

if not csv_files:
    raise SystemExit("未找到任何 CSV。")

# ===== 合并（逐文件读取，顺序追加写出）=====
wrote_header = False
preview = None
total_rows = 0

for i, fp in enumerate(csv_files, 1):
    # 编码回退：utf-8-sig -> utf-8 -> gb18030
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            df = pd.read_csv(fp, encoding=enc, low_memory=False)
            break
        except Exception:
            continue

    # 若缺列则补空
    for col in ("acqtime", "cog", "speed"):
        if col not in df.columns:
            df[col] = np.nan

    # === 更正后的新列（按秒解析；你的“一行代码”）===
    df["acqtime_ymdhm"] = pd.to_datetime(
        pd.to_numeric(df["acqtime"], errors="coerce"), unit="s"
    ).dt.strftime("%Y/%m/%d %H:%M")

    # === 简洁的 COG / Speed 标准化（向量化）===
    x = pd.to_numeric(df["cog"], errors="coerce")
    x = np.where(x > 360, x / 10.0, x)          # 0.1° 情况
    df["cog_deg"] = np.mod(x, 360.0)
    df.loc[np.isclose(df["cog_deg"], 360.0), "cog_deg"] = 0.0
    df["cog_deg"] = df["cog_deg"].round(3)

    s = pd.to_numeric(df["speed"], errors="coerce")
    if (s.dropna() > 60).mean() > 0.05:         # 0.1 节的常见导出
        s = s / 10.0
    s = s.mask(s > 120, np.nan)
    df["speed_knots"] = s.round(3)
    df["speed_mps"] = (df["speed_knots"] * 0.514444).round(3)

    # 新列放到最后
    tail = ["acqtime_ymdhm", "cog_deg", "speed_knots", "speed_mps"]
    df = df[[c for c in df.columns if c not in tail] + tail]

    # 追加写出
    df.to_csv(OUTPUT_CSV, mode="a", header=not wrote_header, index=False, encoding="utf-8-sig")
    wrote_header = True

    total_rows += len(df)
    if preview is None:
        preview = df[["acqtime", "acqtime_ymdhm"]].head()

    print(f"[{i}/{len(csv_files)}] {fp.name} -> {len(df)} 行，累计 {total_rows} 行")

# ===== 完成提示与预览 =====
print(f"\n处理完成，文件已保存至: {OUTPUT_CSV.resolve()}")
print("\n数据预览（acqtime -> acqtime_ymdhm）:")
print(preview)
