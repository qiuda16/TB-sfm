# -*- coding: utf-8 -*-
"""
3_NEW WEIGHT 1016.py  —  POS鲁棒读取修复版
- 解决 pandas ParserError（POS行列不齐/混合分隔/注释）
- 其它 txt 读入也更稳健（engine='python', sep=r'[\s,]+', 编码回退）
- 计算流程、输出文件名与原脚本保持一致
"""

import os
import re
import io
import time
import json
import numpy as np
import pandas as pd
from math import cos
from shapely.geometry import Polygon
from scipy.special import expit

np.set_printoptions(suppress=True)

# ===== 路径配置（保持你的原路径） =====
POSRECORD_PATH = r"G:\data\chengzhen\n\110301\posrecord.txt"
RESULT_DIR = r"G:\data\chengzhen\n\110301\result"
SAVE_DIR    = r"G:\data\chengzhen\n\110301\result"

# 必需文件
CORNER_FILE         = os.path.join(RESULT_DIR, "corner.txt")
GROUND_CENTER_FILE  = os.path.join(RESULT_DIR, "ground_center.txt")
CENTER_FILE         = os.path.join(RESULT_DIR, "center.txt")
TOPO_FILE           = os.path.join(RESULT_DIR, "Topo.txt")
OVERLAP_FILE        = os.path.join(RESULT_DIR, "overclap_Area.txt")

# 视角类型文件（必需）
VIEW_TYPE_FILE      = os.path.join(RESULT_DIR, "view_types_used.txt")

# 可选文件
TEXTURE_FILE        = os.path.join(RESULT_DIR, "texture_entropy.txt")
BUILDING_PROB_FILE  = os.path.join(RESULT_DIR, "building.txt")
DELTAH_IMAGE_FILE   = os.path.join(RESULT_DIR, "delta_h_image.txt")


# ===== 参数配置（与你原脚本一致） =====
class TGTBParams:
    def __init__(self):
        # 建筑概率：sigmoid(theta0 + theta1*h)
        self.theta0 = -2.0
        self.theta1 = 0.05
        # 纹理
        self.kappa = 0.40
        self.lmbda = 0.80
        # 视角相关（用于统计/保持风格）
        self.s = 0.1
        self.a_NN = 0.8
        self.a_NO = 0.6
        self.p_OO = 2.0
        # 归一化
        self.H_norm = 80.0

P = TGTBParams()

# 视角系数 & 正射同视 cosebld 形状
ETA_SAME_NADIR    = 1.0
ETA_SAME_OBLIQUE  = 1.0
ETA_CROSS         = 1.0
NADIR_COSEBLD_EXP   = 1.0
NADIR_COSEBLD_FLOOR = 0.05


# ====== 工具函数 ======
def unit_vec(v):
    n = np.linalg.norm(v)
    return v / (n + 1e-12)

def classify_pair_detailed(type_i, type_j):
    ti = int(type_i); tj = int(type_j)
    if ti == 0 and tj == 0:
        return 'NN', True
    elif (ti == 0 and tj != 0) or (ti != 0 and tj == 0):
        return 'NO', False
    else:
        return ('OO', True) if ti == tj else ('OO', False)

def compute_building_probability(h_values, P):
    return expit(P.theta0 + P.theta1 * h_values)

def omega_texture(Ti, Tj, P):
    T_min = min(Ti, Tj)
    return P.kappa + (1 - P.kappa) * (T_min ** P.lmbda)

def omega_building(B_ij, view_class, P):
    if view_class == 'NN':
        g = 1.0 - P.a_NN * B_ij
    elif view_class == 'NO':
        g = (1.0 - P.a_NO) + P.a_NO * B_ij
    else:
        g = B_ij ** P.p_OO
    return P.s + (1.0 - P.s) * g


# ====== 关键修复：鲁棒读取 POS ======
def _read_text_as_lines(path, encodings):
    with open(path, 'rb') as f:
        raw = f.read()
    last_err = None
    for enc in encodings:
        try:
            txt = raw.decode(enc, errors='strict')
            return txt.splitlines()
        except Exception as e:
            last_err = e
            continue
    raise UnicodeDecodeError(f"无法以这些编码解码 {path} ：{encodings}；最后错误：{last_err}")

def _tokenize_line(line):
    # 去注释(#或//)，trim 后按空白/逗号切分
    line = re.split(r'(?:#|//)', line, maxsplit=1)[0].strip()
    if not line:
        return []
    toks = re.split(r'[\s,]+', line)
    return [t for t in toks if t != '']

def _read_posrecord_flexible(path, encodings=('utf-8-sig','utf-8','gbk','gb2312','gb18030','latin1')):
    lines = _read_text_as_lines(path, encodings)
    rows, lens = [], []
    for ln in lines:
        toks = _tokenize_line(ln)
        if toks:
            rows.append(toks)
            lens.append(len(toks))
    if not rows:
        raise ValueError(f"[POS] 文件为空或全是注释/空行：{path}")

    from collections import Counter
    cnt = Counter(lens)
    print(f"  [POS] 行数={len(rows)}，各行列数分布={dict(sorted(cnt.items()))}")

    max_cols = max(lens)
    for r in rows:
        if len(r) < max_cols:
            r += [''] * (max_cols - len(r))

    df = pd.DataFrame(rows).apply(pd.to_numeric, errors='coerce')

    # 优先第 5/6/7 列（0-based 4/5/6），否则回退到最后 3 列
    if df.shape[1] >= 7 and df.iloc[:, [4,5,6]].notna().sum().sum() > 0:
        omega = df.iloc[:, 4].astype(float).to_numpy()
        phi   = df.iloc[:, 5].astype(float).to_numpy()
        kappa = df.iloc[:, 6].astype(float).to_numpy()
        used_cols = (4,5,6)
    else:
        if df.shape[1] < 3:
            raise ValueError(f"[POS] 有效列不足以获得 omega/phi/kappa（总列数={df.shape[1]}）")
        omega, phi, kappa = df.iloc[:, -3:].astype(float).to_numpy().T
        used_cols = (df.shape[1]-3, df.shape[1]-2, df.shape[1]-1)

    def _rng(a):
        a = a[np.isfinite(a)]
        return (float(np.nanmin(a)) if len(a) else np.nan), (float(np.nanmax(a)) if len(a) else np.nan)

    print(f"  [POS] omega/phi/kappa 取自列索引：{used_cols}；"
          f"omega范围={_rng(omega)}，phi范围={_rng(phi)}，kappa范围={_rng(kappa)}")

    return df, omega, phi, kappa


# ====== 主流程 ======
def main():
    t0 = time.time()
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("[1/9] 读取基础数据...")
    encodings = ['utf-8-sig','utf-8', 'gbk', 'gb2312', 'gb18030', 'latin1']

    # Topo / overlap
    Topo = np.loadtxt(TOPO_FILE)
    n_num = Topo.shape[0]
    overlap_area = np.loadtxt(OVERLAP_FILE)

    # corner
    df_corner = None
    for encoding in encodings:
        try:
            df_corner = pd.read_csv(CORNER_FILE, sep=r'[\s,]+', header=None, engine='python', encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    if df_corner is None:
        raise ValueError(f"无法读取文件 {CORNER_FILE}")
    X_corner = df_corner.iloc[:, [0, 2, 4, 6]].values
    Y_corner = df_corner.iloc[:, [1, 3, 5, 7]].values

    # center
    df_center = None
    for encoding in encodings:
        try:
            df_center = pd.read_csv(CENTER_FILE, sep=r'[\s,]+', header=None, engine='python', encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    if df_center is None:
        raise ValueError(f"无法读取文件 {CENTER_FILE}")
    t_air = df_center.values.astype(float)

    # ground_center
    df_gcenter = None
    for encoding in encodings:
        try:
            df_gcenter = pd.read_csv(GROUND_CENTER_FILE, sep=r'[\s,]+', header=None, engine='python', encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    if df_gcenter is None:
        raise ValueError(f"无法读取文件 {GROUND_CENTER_FILE}")
    t_ground = df_gcenter.values.astype(float)

    def _to_xyz(arr, name):
        if arr.ndim != 2:
            raise ValueError(f"{name} 应该是二维数组, 当前 shape={arr.shape}")
        cols = arr.shape[1]
        if cols == 2:  # 只有 XY，就补一个 0 作为 Z
            return np.hstack([arr.astype(float), np.zeros((arr.shape[0], 1), dtype=float)])
        elif cols >= 3:  # 多余列截到前 3 列
            return arr[:, :3].astype(float)
        else:
            raise ValueError(f"{name} 列数不足（需要 2 或 3 列），当前 shape={arr.shape}")

    t_air = _to_xyz(t_air, "CENTER_FILE")
    t_ground = _to_xyz(t_ground, "GROUND_CENTER_FILE")

    # 可选：强校验
    assert t_air.shape[1] == 3 and t_ground.shape[1] == 3, \
        f"中心点应为 3 列，当前 t_air={t_air.shape}, t_ground={t_ground.shape}"
    # === 修复：POS（可容忍“行列不齐/混合分隔/注释”） ===
    _df_pos, omega, phi, kappa = _read_posrecord_flexible(POSRECORD_PATH, encodings=tuple(encodings))

    print("[2/9] 读取视角类型文件...")
    if not os.path.isfile(VIEW_TYPE_FILE):
        raise FileNotFoundError(f"必需的视角类型文件不存在：{VIEW_TYPE_FILE}")

    df_view = None
    for encoding in encodings:
        try:
            df_view = pd.read_csv(VIEW_TYPE_FILE, sep=r'[\s,]+', header=None, engine='python', encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    if df_view is None:
        raise ValueError(f"无法读取文件 {VIEW_TYPE_FILE}，尝试了所有编码方式")
    view_types_all = df_view.iloc[:, 1].values.astype(int)

    if len(view_types_all) > n_num:
        print(f"  警告：视角类型文件数据过多({len(view_types_all)} > {n_num})，只使用前{n_num}个数据")
        view_types = view_types_all[:n_num]
    elif len(view_types_all) < n_num:
        raise ValueError(f"视角类型数量({len(view_types_all)}) < 影像数({n_num})！")
    else:
        view_types = view_types_all
        print(f"  视角类型文件数据匹配：{n_num}个影像")

    print("[3/9] 计算几何特征...")
    single_area = np.zeros(n_num)
    for i in range(n_num):
        poly = Polygon([(df_corner.iloc[i, 0], df_corner.iloc[i, 1]),
                        (df_corner.iloc[i, 2], df_corner.iloc[i, 3]),
                        (df_corner.iloc[i, 4], df_corner.iloc[i, 5]),
                        (df_corner.iloc[i, 6], df_corner.iloc[i, 7])])
        single_area[i] = abs(poly.area)

    Q_overlap = np.zeros((n_num, n_num))
    Q_gpc     = np.zeros((n_num, n_num))
    B_h       = np.zeros((n_num, n_num))
    int_angle = np.zeros((n_num, n_num))
    Q_azimuth = np.zeros((n_num, n_num))

    ref_vec = np.array([1.0, 0.0]) if n_num < 10 else unit_vec(t_ground[10] - t_ground[5])[:2]

    for i in range(n_num):
        for j in range(i + 1, n_num):
            if Topo[i, j] <= 0:
                continue

            if min(single_area[i], single_area[j]) > 1e-12:
                Q_overlap[i, j] = Q_overlap[j, i] = overlap_area[i, j] / min(single_area[i], single_area[j])

            gro_dist = np.linalg.norm(t_ground[j] - t_ground[i])
            Q_gpc[i, j] = Q_gpc[j, i] = P.H_norm / (gro_dist + P.H_norm)

            baseline = np.linalg.norm(t_air[j] - t_air[i])
            B_h[i, j] = B_h[j, i] = baseline / P.H_norm

            vi = t_air[i] - t_ground[i]
            vj = t_air[j] - t_ground[j]

            int_angle[i, j] = int_angle[j, i] = np.clip(np.dot(unit_vec(vi), unit_vec(vj)), -1, 1)

            if gro_dist > 1e-9:
                dir_vec = unit_vec(t_ground[j] - t_ground[i])[:2]
                c = np.clip(np.dot(dir_vec, ref_vec), -1, 1)
                Q_azimuth[i, j] = Q_azimuth[j, i] = abs(2 * c ** 2 - 1)

    print("[4/9] 计算基础权重（保留对照）...")
    w_base = np.zeros((n_num, n_num))
    pair_types = np.empty((n_num, n_num), dtype='U10')
    use_same_view_formula = np.zeros((n_num, n_num), dtype=bool)

    for i in range(n_num):
        for j in range(i + 1, n_num):
            if Topo[i, j] <= 0:
                continue
            basic_type, is_same_view = classify_pair_detailed(view_types[i], view_types[j])
            if basic_type == 'OO' and not is_same_view:
                pair_types[i, j] = pair_types[j, i] = 'OO_diff'
            elif basic_type == 'OO' and is_same_view:
                pair_types[i, j] = pair_types[j, i] = 'OO_same'
            else:
                pair_types[i, j] = pair_types[j, i] = basic_type
            use_same_view_formula[i, j] = use_same_view_formula[j, i] = is_same_view

            if is_same_view:
                w_base[i, j] = Topo[i, j] * Q_azimuth[i, j] * \
                               (int_angle[i, j] + Q_overlap[i, j] +
                                int_angle[i, j] * Q_overlap[i, j] + Q_gpc[i, j]) / 4
            else:
                w_base[i, j] = Topo[i, j] * Q_azimuth[i, j] * \
                               (int_angle[i, j] + Q_overlap[i, j] / (B_h[i, j] + 1e-12)) / 2
            w_base[j, i] = w_base[i, j]

    print("[5/9] 处理建筑概率向量 b_vec...")
    if os.path.isfile(BUILDING_PROB_FILE):
        df_bldg = None
        for encoding in encodings:
            try:
                df_bldg = pd.read_csv(BUILDING_PROB_FILE, sep=r'[\s,]+', header=None, engine='python', encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        if df_bldg is not None:
            if df_bldg.shape[1] >= 2:
                b_vec_all = df_bldg.iloc[:, 1].values.astype(float)
            else:
                b_vec_all = df_bldg.iloc[:, 0].values.astype(float)
            if len(b_vec_all) > n_num:
                b_vec = b_vec_all[:n_num]
            elif len(b_vec_all) < n_num:
                b_vec = np.zeros(n_num)
                b_vec[:len(b_vec_all)] = b_vec_all
                b_vec[len(b_vec_all):] = 0.5
            else:
                b_vec = b_vec_all
        else:
            b_vec = None
    else:
        b_vec = None

    if b_vec is None:
        if os.path.isfile(DELTAH_IMAGE_FILE):
            df_dh = None
            for encoding in encodings:
                try:
                    df_dh = pd.read_csv(DELTAH_IMAGE_FILE, sep=r'[\s,]+', header=None, engine='python', encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            if df_dh is not None:
                if df_dh.shape[1] >= 2:
                    dh_img_all = df_dh.iloc[:, 1].values.astype(float)
                else:
                    dh_img_all = df_dh.iloc[:, 0].values.astype(float)
                if len(dh_img_all) > n_num:
                    dh_img = dh_img_all[:n_num]
                elif len(dh_img_all) < n_num:
                    dh_img = np.zeros(n_num)
                    dh_img[:len(dh_img_all)] = dh_img_all
                else:
                    dh_img = dh_img_all
            else:
                Zc = t_air[:, 2]
                dh_img = np.zeros(n_num)
                for i in range(n_num):
                    neighbors = [abs(Zc[i] - Zc[j]) for j in range(n_num) if Topo[i, j] > 0 and i != j]
                    dh_img[i] = np.median(neighbors) if neighbors else 0
        else:
            Zc = t_air[:, 2]
            dh_img = np.zeros(n_num)
            for i in range(n_num):
                neighbors = [abs(Zc[i] - Zc[j]) for j in range(n_num) if Topo[i, j] > 0 and i != j]
                dh_img[i] = np.median(neighbors) if neighbors else 0
        b_vec = compute_building_probability(dh_img, P)

    print("[6/9] 处理纹理复杂度向量 T_vec...")
    if os.path.isfile(TEXTURE_FILE):
        df_tex = None
        for encoding in encodings:
            try:
                df_tex = pd.read_csv(TEXTURE_FILE, sep=r'[\s,]+', header=None, engine='python', encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        if df_tex is not None:
            if df_tex.shape[1] >= 2:
                T_vec_all = np.clip(df_tex.iloc[:, 1].values, 0, 1)
            else:
                T_vec_all = np.clip(df_tex.iloc[:, 0].values, 0, 1)
            if len(T_vec_all) > n_num:
                T_vec = T_vec_all[:n_num]
            elif len(T_vec_all) < n_num:
                T_vec = np.ones(n_num) * 0.5
                T_vec[:len(T_vec_all)] = T_vec_all
            else:
                T_vec = T_vec_all
        else:
            print("  警告：无法读取纹理文件，使用默认值 0.5")
            T_vec = np.ones(n_num) * 0.5
    else:
        T_vec = np.ones(n_num) * 0.5

    print("[7/9] 计算TGTB集成权重（NN用cosebld，OO_same保持原式，异视不变）...")
    w_tgtb = np.zeros((n_num, n_num))
    factor_tex  = np.zeros((n_num, n_num))
    factor_bldg = np.zeros((n_num, n_num))

    for i in range(n_num):
        for j in range(i + 1, n_num):
            if Topo[i, j] <= 0:
                continue
            e_tex_ij = 0.5 * (T_vec[i] + T_vec[j])
            e_bld_ij = 0.5 * (np.clip(b_vec[i], 0, 1) + np.clip(b_vec[j], 0, 1))
            factor_tex[i, j]  = factor_tex[j, i]  = e_tex_ij
            factor_bldg[i, j] = factor_bldg[j, i] = e_bld_ij

            pre = Topo[i, j] * Q_azimuth[i, j] * e_tex_ij

            vi = int(view_types[i]); vj = int(view_types[j])
            same_nadir   = (vi == 0 and vj == 0)
            same_oblique = (vi in (1,2,3,4) and vj in (1,2,3,4) and vi == vj)

            if same_nadir:
                base = 0.5 * (1.0 + cos(np.pi * float(np.clip(e_bld_ij, 0.0, 1.0))))
                non_build = max(base, NADIR_COSEBLD_FLOOR) ** NADIR_COSEBLD_EXP
                num = (int_angle[i, j] + Q_overlap[i, j] +
                       int_angle[i, j] * Q_overlap[i, j] + Q_gpc[i, j] +
                       ETA_SAME_NADIR * (Q_overlap[i, j] * non_build))
                den = 4.0 + ETA_SAME_NADIR
            elif same_oblique:
                num = (int_angle[i, j] + Q_overlap[i, j] +
                       int_angle[i, j] * Q_overlap[i, j] + Q_gpc[i, j] +
                       ETA_SAME_OBLIQUE * (Q_overlap[i, j] * e_bld_ij))
                den = 4.0 + ETA_SAME_OBLIQUE
            else:
                overlap_term = Q_overlap[i, j] / (B_h[i, j] + 1e-12)
                num = (int_angle[i, j] + overlap_term +
                       ETA_CROSS * (Q_overlap[i, j] * e_bld_ij))
                den = 2.0 + ETA_CROSS

            w = pre * (num / (den + 1e-12))
            w = float(np.clip(w, 0.0, 1.0))
            w_tgtb[i, j] = w_tgtb[j, i] = w

    print("[8/9] 生成统计报告...")
    nn_count      = np.sum(pair_types == 'NN')
    no_count      = np.sum(pair_types == 'NO')
    oo_same_count = np.sum(pair_types == 'OO_same')
    oo_diff_count = np.sum(pair_types == 'OO_diff')

    w_positive = w_tgtb[w_tgtb > 0]
    stats = {
        "n_images": int(n_num),
        "n_edges": int(np.sum(Topo > 0) / 2),
        "pair_distribution": {
            "NN": int(nn_count / 2),
            "NO": int(no_count / 2),
            "OO_same": int(oo_same_count / 2),
            "OO_diff": int(oo_diff_count / 2)
        },
        "formula_usage": {
            "NN_cosebld": int(np.sum(pair_types == 'NN') / 2),
            "OO_same":    int(np.sum(pair_types == 'OO_same') / 2),
            "cross_view": int((np.sum(pair_types == 'NO') + np.sum(pair_types == 'OO_diff')) / 2),
        },
        "weight_statistics": {
            "mean": float(np.mean(w_positive)) if len(w_positive) > 0 else 0,
            "std":  float(np.std(w_positive))  if len(w_positive) > 0 else 0,
            "min":  float(np.min(w_positive))  if len(w_positive) > 0 else 0,
            "max":  float(np.max(w_positive))  if len(w_positive) > 0 else 0,
            "q25":  float(np.percentile(w_positive, 25)) if len(w_positive) > 0 else 0,
            "q50":  float(np.percentile(w_positive, 50)) if len(w_positive) > 0 else 0,
            "q75":  float(np.percentile(w_positive, 75)) if len(w_positive) > 0 else 0
        },
        "parameters": {
            "eta_same_nadir":    ETA_SAME_NADIR,
            "eta_same_oblique":  ETA_SAME_OBLIQUE,
            "eta_cross":         ETA_CROSS,
            "nadir_cosebld_exp": NADIR_COSEBLD_EXP,
            "nadir_cosebld_floor": NADIR_COSEBLD_FLOOR,
            "texture": {"kappa": P.kappa, "lambda": P.lmbda},
            "building": {"s": P.s, "a_NN": P.a_NN, "a_NO": P.a_NO, "p_OO": P.p_OO},
            "H_norm": P.H_norm,
        }
    }

    print("[9/9] 保存结果...")
    np.savetxt(os.path.join(SAVE_DIR, "weight_base.txt"), w_base, fmt='%.8f')
    np.savetxt(os.path.join(SAVE_DIR, "weight_tgtb.txt"), w_tgtb, fmt='%.8f')
    np.savetxt(os.path.join(SAVE_DIR, "weight_new.txt"), w_tgtb, fmt='%.8f')  # 兼容输出
    np.savetxt(os.path.join(SAVE_DIR, "factor_texture.txt"),  factor_tex,  fmt='%.8f')
    np.savetxt(os.path.join(SAVE_DIR, "factor_building.txt"), factor_bldg, fmt='%.8f')
    np.savetxt(os.path.join(SAVE_DIR, "building_prob.txt"),
               np.column_stack((np.arange(n_num), b_vec)), fmt='%d %.6f')

    with open(os.path.join(SAVE_DIR, "pair_types_detailed.txt"), 'w') as f:
        for i in range(n_num):
            for j in range(i + 1, n_num):
                if Topo[i, j] > 0:
                    if pair_types[i, j] == 'NN':
                        formula = "NN_cosebld"
                    elif pair_types[i, j] == 'OO_same':
                        formula = "OO_same"
                    else:
                        formula = "cross_view"
                    f.write(f"{i} {j} {pair_types[i, j]} {formula}\n")

    # 也把 view_types 保存一份（你原脚本有）
    with open(os.path.join(SAVE_DIR, "view_types_used.txt"), 'w') as f:
        for i in range(n_num):
            f.write(f"{i} {view_types[i]}\n")

    with open(os.path.join(SAVE_DIR, "tgtb_report.json"), 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    t1 = time.time()
    print("="*50)
    print("[完成] TGTB权重计算完成")
    print(f"输出目录：{SAVE_DIR}")
    print("主要文件：weight_base.txt, weight_tgtb.txt(=weight_new.txt), pair_types_detailed.txt, tgtb_report.json")
    print(f"配对统计：NN={int(nn_count/2)} NO={int(no_count/2)} OO_same={int(oo_same_count/2)} OO_diff={int(oo_diff_count/2)}")
    print(f"总耗时：{t1 - t0:.2f}s")
    print("="*50)


if __name__ == "__main__":
    main()
