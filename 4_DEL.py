# -*- coding: utf-8 -*-
"""
Delete or Keep Images by TXT List (Simplified)
================================================
这个版本已经把路径写死了，你直接运行即可：
 - 会从 `G:\data\chengzhen\new\images` 里删除 `removed_nodes.txt` 指定的图像。
 - 删除方式是“移动到隔离夹 `_deleted_by_script`”，不是永久删除。
"""

import os, shutil
import numpy as np
from pathlib import Path

# ================= 配置 =================
images_dir = Path(r"E:\cz\Axr\4suijishan-shandian\img\cam1")
txt_path   = Path(r"E:\cz\Axr\4suijishan-shandian\result\removed_nodes.txt")
quarantine = images_dir / "_deleted_by_script"  # 隔离夹
indices_base = "auto"  # 自动判断是0基还是1基
# ========================================

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

def natural_key(s):
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def build_index(images_dir: Path):
    files = [p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    return sorted(files, key=lambda p: natural_key(p.name))

def to_zero_based(idxs, N, base="auto"):
    arr = np.array([int(x) for x in idxs], dtype=int).reshape(-1)
    if base == "auto":
        if arr.min() >= 1 and arr.max() <= N:
            arr = arr - 1
    elif base == "1":
        arr = arr - 1
    return arr[(arr >= 0) & (arr < N)]

# 读取 txt
with open(txt_path, "r", encoding="utf-8") as f:
    tokens = [t.strip() for t in f if t.strip()]

files_sorted = build_index(images_dir)
N = len(files_sorted)
print(f"共找到 {N} 张图像")

# 判断是索引还是文件名
if all(t.isdigit() for t in tokens):
    idxs = to_zero_based(tokens, N, base=indices_base)
    targets = [files_sorted[i] for i in idxs]
else:
    stems = {p.stem.lower(): p for p in files_sorted}
    names = {p.name.lower(): p for p in files_sorted}
    targets = []
    for t in tokens:
        tl = t.lower()
        if Path(t).suffix:
            if tl in names: targets.append(names[tl])
        else:
            if tl in stems: targets.append(stems[tl])

print(f"将删除 {len(targets)} 张")
for p in targets[:10]:
    print("  -", p.name)
if len(targets) > 10:
    print(f"  ... 共 {len(targets)} 张")

# 执行移动
quarantine.mkdir(parents=True, exist_ok=True)
for p in targets:
    shutil.move(str(p), str(quarantine / p.name))

print("[DONE] 已移动到隔离夹:", quarantine)
