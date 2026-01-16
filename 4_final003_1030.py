# -*- coding: utf-8 -*-
from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Tuple

"""
4_final003.py —— 修正版
- 修复了字符串换行被拆行导致的 SyntaxError（统一用 "\n"）。
- 修复了误用中文字符的 API 名（add_nodes从 -> add_nodes_from）。
- 集成稳定性增强：
  * 把 OPENBLAS/MKL/OMP 线程环境变量与递归栈设置放在最顶部（任何第三方 import 之前）。
  * 使用非递归 Tarjan 算法替代 nx.bridges，避免深递归在 Windows 上导致 0xC0000005。
- Step4 维持“视角约束 + swap/删边”逻辑；其余步骤不变。

注：edge_changes.txt 只写一次头，避免重复。
"""

# ---- 把环境变量与栈上限放在最顶部（在任何第三方 import 之前）----
import os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.setrecursionlimit(1_000_000)
# -------------------------------------------------------------------

import csv
import json
import time
import math
import random
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
import networkx as nx
import heapq

# ================ 基础工具 ================
def now():
    return time.strftime("%H:%M:%S")

def log(msg: str):
    sys.stdout.write(f"[{now()}] {msg}\n")
    sys.stdout.flush()

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


# ================ 路径配置（按需修改） ================
RESULT_DIR = os.path.abspath(r"E:\cz\ADSCN")

WEIGHT_FILE_CANDIDATES = [
    os.path.join(RESULT_DIR, "weight_new.txt"),
]
TOPO_FILE = os.path.join(RESULT_DIR, "Topo.txt")
VIEW_LABELS_PATH = os.path.join(RESULT_DIR, "view_types_used.txt")  # 允许多列，自动识别目标列
OVERLAP_CSV = os.path.join(RESULT_DIR, "overclap_Area.txt")  # 可选

# 输出文件
SCN_CSV = os.path.join(RESULT_DIR, "SCN.csv")
MATCHING_XLSX = os.path.join(RESULT_DIR, "matching.xlsx")
KEPT_NODES_TXT = os.path.join(RESULT_DIR, "kept_nodes.txt")
REMOVED_NODES_TXT = os.path.join(RESULT_DIR, "removed_nodes.txt")
REPORT_JSON = os.path.join(RESULT_DIR, "edge_select_report.json")

# 新增输出
EDGE_CHANGES_TXT = os.path.join(RESULT_DIR, "edge_changes.txt")
LAMBDA2_PROGRESS_CSV = os.path.join(RESULT_DIR, "lambda2_progress.csv")

# ================ 超参数配置（按需修改） ================
RANDOM_SEED = 2025
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# 设施选址剪节点（若不想剪，KEEP_RATIO=1.0）
DO_PRUNE = False
KEEP_RATIO = 0.99

# ====== Auto-stop facility-location pruning (disable KEEP_RATIO) ======
AUTO_STOP_PRUNE = False              # 使用边际效益自动停止（CELF+阈值）；False 则走配额式删点
GAIN_STOP = 1e-6                    # 绝对增益阈值（<=则认为过低）
GAIN_STOP_REL = 0.005                # 相对初始最大增益的比例阈值（0.5%~2%较常用）
MIN_KEPT = 0                        # 至少保留到多少个再允许停止
PATIENCE = 5                        # 连续多少次满足“过低”才真正停止（防抖）
SELF_UTILITY = 0.0                  # 设施选址的自覆盖 s_ii

# ====== Nadir-attachment guard (node-level connectivity) ======
CONNECTIVITY_GUARD = False          # 删点后执行“挂骨干”守卫，保证节点层面连通
NADIR_ATTACH_K = 1                  # 每个保留的倾斜至少挂到 k 条正射（1 或 2）
CG_TOPO_THR = 0.30                  # 判定用松阈值：拓扑/几何
CG_WEIGHT_THR = 0.05                # 判定用松阈值：权重/相似
NADIR_ATTACH_MODE = "drop"          # 'drop' | 'relax' | 'add'
CG_RELAX_STEPS = [(0.25, 0.03)]     # relax 阶梯
CG_ADD_BUDGET_RATIO = 0.03          # add 模式回补预算比例（相对已保留数）
CG_LOG_FILE = "node_connect_guard.txt"

GROUPS = 5  # 若无真实标签时按索引等分

# --- 视角驱动删点（正射永不删除）开关 ---
PRUNE_KEEP_NADIR_DEL_OBLIQUE = False     # 启用视角删点：正射(=0)强制保留，仅在倾斜中删
NADIR_LABELS = {0}                      # 正射标签集合（你的数据正射=0）
STRICT_GUARD_AT_EXPORT = True           # 在导出前再次强制修正，确保正射从不出现在删除清单

# 候选边约束
WEIGHT_THRESHOLD = 0.08
TOPO_THR = 0.5
RELAX_TOPO_THR = 0.30  # Step4 放宽 T 阈值时使用

# Disparity Filter 显著性阈值
ALPHA_DF = 0.2 # 可调成 0.2/0.3 让 DF 保留更多边

# 骨干设置（DF ∪ MST-bridges；KNN 可选）
BACKBONE_KNN_K = 0  # <=0 跳过 KNN 兜底；如需"温和预热"可设 3~4
BACKBONE_MIN_DEG = 3

# ============ 新的视角约束参数 ============
MAX_DEGREE = 8  # 每个节点最多8条边
MIN_SAME_VIEW = 3  # 每个节点最少3条同视角边
EXPAND_TO_ALL_W = True  # 候选不足时扩展到全W
EXPAND_WEIGHT_MIN = 0.1  # 扩展时的最小权重阈值
OVERLAP_MIN_THR = 0.2  # 若提供 overlap，补边时的最低阈值过滤

# λ2补强（归一化拉普拉斯 λ∈[0,2]）
LAMBDA2_TARGET = 0.60
LAMBDA2_MAX_RATIO = 0.05
LAMBDA2_RECOMP_FREQ = 50

# 旧回填（用 λ2 替代）
DISABLE_OLD_BACKFILL = False


# ================ I/O ================
def load_matrix_auto(path: str, symmetrize=True) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path, header=None, engine="python", sep=None)
    A = df.values.astype(float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"{path} 不是方阵：{A.shape}")
    if symmetrize:
        A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    return A


def try_load_weight() -> Tuple[np.ndarray, str]:
    tried = []
    last_err = None
    for p in WEIGHT_FILE_CANDIDATES:
        tried.append(p)
        try:
            W = load_matrix_auto(p, symmetrize=True)
            log(f"[OK] 已加载权重矩阵：{p}  shape={W.shape}")
            return W, p
        except Exception as e:
            log(f"[Info] 读取失败：{p} —— {e}")
            last_err = e
    raise RuntimeError(
        "未找到可用的权重矩阵。\n"
        "已尝试路径：\n  - " + "\n  - ".join(tried) + "\n"
        f"最后错误：{last_err}"
    )


def try_load_view_labels(n_expected: int, path: str = VIEW_LABELS_PATH) -> Optional[np.ndarray]:
    """更健壮的视角标签读取：
    - .npy 直接载入
    - 文本/CSV：若有表头并包含 view/type/vt/v 等列名，优先取该列；否则取**最后一列**
    - 列数不匹配或解析失败则返回 None（主流程会索引等分兜底）
    """
    try:
        if not os.path.exists(path):
            log(f"[Info] 未提供视角标签文件：{path}，将按索引等分进行分组。")
            return None
        ext = os.path.splitext(path)[1].lower()
        if ext == ".npy":
            labels = np.load(path).astype(int).reshape(-1)
        else:
            # 先尝试读取表头（若无表头这里会读到整数索引列名）
            header_try = pd.read_csv(path, engine="python", sep=None, nrows=0)
            target_col = None
            for name in header_try.columns:
                nm = str(name).lower()
                if nm in ("view", "views", "type", "vt", "v"):
                    target_col = name
                    break
            if target_col is not None:
                df = pd.read_csv(path, engine="python", sep=None, usecols=[target_col])
                labels = df.iloc[:, 0].astype(int).values.reshape(-1)
            else:
                # 无明确命名列：读取为无表头，取最后一列
                df = pd.read_csv(path, header=None, engine="python", sep=None)
                labels = df.iloc[:, -1].astype(int).values.reshape(-1)
        if labels.size != n_expected:
            log(f"[Warn] 视角标签数量({labels.size})与节点数({n_expected})不一致，将按索引等分分组兜底。")
            return None
        log(f"[OK] 已加载视角标签：{path}；类别范围={int(labels.min())}..{int(labels.max())}")
        return labels
    except Exception as e:
        log(f"[Warn] 加载视角标签失败：{e}，将按索引等分分组兜底。")
        return None


def try_load_overlap(n_expected: int, path: str = OVERLAP_CSV) -> Optional[np.ndarray]:
    if not os.path.exists(path):
        log(f"[Info] 未提供 overlap 文件：{path}，将不在补边时使用 overlap 限制。")
        return None
    try:
        M = load_matrix_auto(path, symmetrize=True)
        if M.shape[0] != n_expected:
            log(f"[Warn] overlap 矩阵维度不匹配：期望 {n_expected}，得到 {M.shape[0]}；忽略。")
            return None
        return M
    except Exception as e:
        log(f"[Warn] 读取 overlap 失败：{e}；忽略。")
        return None



def _compute_node_mask_with_nadir_guard(W: np.ndarray, T: np.ndarray, view_labels: np.ndarray,
                                        keep_ratio: float, topo_thr: float, nadir_labels: set) -> np.ndarray:
    """
    计算满足全局 KEEP_RATIO 的 node_mask，且保证 nadir（标签∈nadir_labels）全部保留。
    若强制保留后超过目标保留数，仅在“非正射已选集合”内按节点强度(弱->强)回退；
    若未达标，仅在“非正射未选集合”内按节点强度(强->弱)补齐。
    节点强度：sum_j W[i,j] 仅统计 T[i,j] >= topo_thr。
    """
    n = W.shape[0]
    labs = np.asarray(view_labels, dtype=int).reshape(-1)
    assert labs.size == n, "[Err] 视角标签长度与节点数不符"
    is_nadir = np.isin(labs, list(nadir_labels))
    # 初始：全 False，先放入所有正射
    mask = np.zeros(n, dtype=bool)
    mask[is_nadir] = True
    target = int(np.ceil(max(0.0, min(1.0, keep_ratio)) * n))
    # 强度
    topo_mask = (T >= topo_thr)
    strength = (W * topo_mask).sum(axis=1)
    cur = int(mask.sum())
    if cur < target:
        need = target - cur
        cand = np.where(~is_nadir & ~mask)[0]
        order = cand[np.argsort(-strength[cand], kind="stable")]
        add = order[:need]
        mask[add] = True
    elif cur > target:
        need = cur - target
        cand = np.where(~is_nadir & mask)[0]
        order = cand[np.argsort(strength[cand], kind="stable")]
        drop = order[:need]
        mask[drop] = False
    # 最终安全断言：正射必须在保留集中
    assert not np.any(np.isin(np.where(~mask)[0], np.where(is_nadir)[0])), "[Err] 正射进入删除集，请检查标签读取"
    return mask
# ================ 删节点（设施选址 / 子模覆盖） ================
class CELFHeapItem:
    __slots__ = ("neg_gain", "node", "last_it")
    def __init__(self, neg_gain, node, last_it):
        self.neg_gain = neg_gain
        self.node = node
        self.last_it = last_it
    def __lt__(self, other):
        return self.neg_gain < other.neg_gain  # Python heapq为最小堆

def get_groups_by_index(n: int, groups: int = 5):
    if groups <= 0:
        return np.zeros(n, dtype=int)
    position = max(1, n // groups)
    return np.minimum(np.arange(n) // position, groups - 1).astype(int)

def facility_location_prune(W: np.ndarray, T: np.ndarray,
                            keep_ratio: float = 0.7, groups: int = 5,
                            group_keep_ratio: float = 0.7,
                            thr: float = 1e-8, use_celf: bool = True,
                            self_utility: float = 0.0, verbose: bool = False):
    """
    设施选址删节点（与 test 版一致）：
      f(S)=Σ_i max_{j∈S} s_ij，|S|=K，K=ceil(keep_ratio*n)
      s_ij = W[i,j]（仅在 Topo∧权阈 > thr 的边上非零）；可加 s_ii=self_utility
      组配额：每组至少 L_g=ceil(|V_g|*group_keep_ratio)
      CELF 懒惰贪心两阶段：A 逐组满足配额；B 全局补齐到 K
    """
    n = W.shape[0]
    K = int(np.ceil(keep_ratio * n))
    if K <= 0:   return np.array([], dtype=int), np.arange(n, dtype=int)
    if K >= n:   return np.arange(n, dtype=int), np.array([], dtype=int)

    # 构造“设施→客户”邻接
    adj_idx = [[] for _ in range(n)]
    adj_wgt = [[] for _ in range(n)]
    for i in range(n):
        wi = W[i]; Ti = T[i]
        js = np.where((wi > thr) & (Ti > 0.5))[0]  # 与 test 保持一致：Topo>0.5
        for j in js:
            adj_idx[j].append(i)
            adj_wgt[j].append(float(wi[j]))
        if self_utility > 0.0:
            adj_idx[i].append(i)
            adj_wgt[i].append(float(self_utility))

    # 分组及配额
    gid = get_groups_by_index(n, groups)
    group_sizes = np.array([(gid == g).sum() for g in range(groups)], dtype=int) if groups > 0 else np.array([n])
    group_quota = (np.ceil(group_sizes * group_keep_ratio).astype(int) if groups > 0 else np.array([K]))
    quota_total = int(group_quota.sum()) if groups > 0 else K
    quota_total = min(quota_total, K)

    # 当前覆盖值
    val = np.zeros(n, dtype=float)
    selected = []
    selected_mask = np.zeros(n, dtype=bool)
    sel_cnt_g = np.zeros(groups, dtype=int) if groups > 0 else np.array([0])

    # 初始边际增益
    init_gain = np.zeros(n, dtype=float)
    for j in range(n):
        init_gain[j] = float(sum(adj_wgt[j])) if adj_wgt[j] else 0.0

    # 全局 CELF 堆（用于阶段B）
    heap_global = [CELFHeapItem(neg_gain=-init_gain[j], node=j, last_it=-1) for j in range(n)]
    heapq.heapify(heap_global)

    def recompute_gain(j: int) -> float:
        idx = adj_idx[j]; w = adj_wgt[j]
        if not idx: return 0.0
        vv = val[np.array(idx, dtype=int)]
        ww = np.array(w, dtype=float)
        diff = ww - vv
        pos = diff > 1e-15
        if not np.any(pos): return 0.0
        return float(diff[pos].sum())

    def apply_select(j: int):
        selected.append(j)
        selected_mask[j] = True
        if groups > 0:
            sel_cnt_g[gid[j]] += 1
        if adj_idx[j]:
            idx = np.array(adj_idx[j], dtype=int)
            ww = np.array(adj_wgt[j], dtype=float)
            np.maximum.at(val, idx, ww)

    # 阶段A：逐组 CELF 满足配额
    it = 0
    if groups > 0 and quota_total > 0:
        for g in range(groups):
            need = int(group_quota[g] - sel_cnt_g[g])
            need = min(need, max(0, K - len(selected)))
            if need <= 0: 
                continue
            heap_g = []
            for j in range(n):
                if (not selected_mask[j]) and (gid[j] == g):
                    heapq.heappush(heap_g, CELFHeapItem(neg_gain=-init_gain[j], node=j, last_it=-1))
            while need > 0 and heap_g:
                top = heapq.heappop(heap_g)
                j = top.node
                if selected_mask[j]: 
                    continue
                if top.last_it == it:
                    apply_select(j)
                    need -= 1
                    it += 1
                else:
                    true_gain = recompute_gain(j)
                    heapq.heappush(heap_g, CELFHeapItem(neg_gain=-true_gain, node=j, last_it=it))
                if len(selected) >= K:
                    break
            if len(selected) >= K:
                break

    # 阶段B：全局补齐到 K
    while len(selected) < K and heap_global:
        top = heapq.heappop(heap_global)
        j = top.node
        if selected_mask[j]:
            continue
        if top.last_it == it:
            apply_select(j)
            it += 1
        else:
            true_gain = recompute_gain(j)
            heapq.heappush(heap_global, CELFHeapItem(neg_gain=-true_gain, node=j, last_it=it))

    keep_idx = np.array(sorted(selected), dtype=int)
    remove_mask = np.ones(n, dtype=bool)
    remove_mask[keep_idx] = False
    remove_idx = np.where(remove_mask)[0]
    return keep_idx, remove_idx

# ================ 构图 & DF ================
def build_graph_from_weight_masked(W: np.ndarray, T: np.ndarray, node_mask: np.ndarray, thr: float) -> nx.Graph:
    n = W.shape[0]
    G = nx.Graph()
    active = [i for i in range(n) if node_mask[i]]
    G.add_nodes_from(active)
    for i in active:
        wi = W[i]; Ti = T[i]
        for j in range(i + 1, n):
            if not node_mask[j]:
                continue
            if Ti[j] > TOPO_THR and wi[j] > thr:
                G.add_edge(i, j, w=float(wi[j]))
    return G


def disparity_filter(G: nx.Graph, alpha: float = 0.05) -> nx.Graph:
    """稳健版 Disparity Filter（Serrano et al., 2009）"""
    deg = {}
    strength = {}
    for i in G.nodes():
        nbrs = G[i]
        ki = len(nbrs)
        si = 0.0
        for _, d in nbrs.items():
            si += float(d.get('w', 1.0))
        deg[i] = ki
        strength[i] = si

    min_alpha = {}
    for i in G.nodes():
        ki = deg[i]
        si = strength[i]
        if ki <= 1 or si <= 0.0:
            for j in G.neighbors(i):
                e = (i, j) if i < j else (j, i)
                prev = min_alpha.get(e, 1.0)
                if 0.0 < prev:
                    min_alpha[e] = 0.0
            continue
        for j, d in G[i].items():
            w = float(d.get('w', 1.0))
            p = w / si
            alpha_ij = (1.0 - p) ** (ki - 1)
            e = (i, j) if i < j else (j, i)
            prev = min_alpha.get(e, 1.0)
            if alpha_ij < prev:
                min_alpha[e] = alpha_ij

    H = nx.Graph()
    H.add_nodes_from(G.nodes())
    for u, v, d in G.edges(data=True):
        e = (u, v) if u < v else (v, u)
        a = min_alpha.get(e, 1.0)
        if a < alpha:
            H.add_edge(u, v, w=float(d.get('w', 1.0)))
    return H


def build_backbone_df_union_mst(G_full: nx.Graph, W: np.ndarray, alpha_df: float = 0.05) -> Tuple[nx.Graph, int, int]:
    """DF ∪ MST-bridges：先 DF 后 MST 只加跨分量的桥"""
    G_df = disparity_filter(G_full, alpha=alpha_df)
    df_edges = G_df.number_of_edges()

    G_sp = nx.Graph(); G_sp.add_nodes_from(G_full.nodes())
    for u, v, d in G_df.edges(data=True):
        G_sp.add_edge(u, v, w=float(d.get('w', W[u, v])))

    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    for u in G_sp.nodes():
        parent[u] = u
    for u, v in G_sp.edges():
        union(u, v)

    roots = set(find(u) for u in G_sp.nodes())
    comps = len(roots)
    if comps <= 1:
        return G_sp, df_edges, 0

    MST_full = nx.maximum_spanning_tree(G_full, weight='w')

    bridges = 0
    for u, v, d in MST_full.edges(data=True):
        if union(u, v):
            G_sp.add_edge(u, v, w=float(d.get('w', W[u, v])))
            bridges += 1
            comps -= 1
            if comps <= 1:
                break

    return G_sp, df_edges, bridges


# ============ 非递归 Tarjan 桥检测（替代 nx.bridges） ============
def _bridges_nonrecursive(G: nx.Graph):
    """返回集合 {(min(u,v), max(u,v))}，迭代版 Tarjan，避免递归崩溃。"""
    nodes = list(G.nodes())
    idx_of = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    if n == 0:
        return set()

    disc = [-1] * n
    low = [0] * n
    parent = [-1] * n
    t = 0
    bridges = set()
    neigh_iters = [None] * n

    for root_idx in range(n):
        if disc[root_idx] != -1:
            continue
        stack = []
        u = root_idx
        disc[u] = t; low[u] = t; t += 1
        neigh_iters[u] = iter(G[nodes[u]])
        stack.append(u)
        while stack:
            u = stack[-1]
            it = neigh_iters[u]
            try:
                v_node = next(it)
                v = idx_of[v_node]
                if disc[v] == -1:
                    parent[v] = u
                    disc[v] = t; low[v] = t; t += 1
                    neigh_iters[v] = iter(G[nodes[v]])
                    stack.append(v)
                elif v != parent[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            except StopIteration:
                stack.pop()
                p = parent[u]
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p]:
                        a, b = nodes[p], nodes[u]
                        if a > b: a, b = b, a
                        bridges.add((a, b))
    return bridges


# ================ Step4：新的视角约束选边策略（加入删/换边） ================
def select_edges_new_constraints(
        W: np.ndarray, T: np.ndarray, node_mask: np.ndarray, view_labels: np.ndarray,
        G_init: Optional[nx.Graph] = None,
        overlap: Optional[np.ndarray] = None,
        weight_base_thr: float = WEIGHT_THRESHOLD,
        expand_to_all_w: bool = EXPAND_TO_ALL_W,
        expand_weight_min: float = EXPAND_WEIGHT_MIN,
        overlap_thr: Optional[float] = OVERLAP_MIN_THR,
        max_degree: int = MAX_DEGREE,
        min_same_view: int = MIN_SAME_VIEW,
        relax_topo_thr: float = RELAX_TOPO_THR,
        edge_changes_path: str = EDGE_CHANGES_TXT
) -> Tuple[np.ndarray, dict]:
    """
    新的视角约束策略（仅此处较原版增强）：
      1) 入口轻量预裁剪：若有节点度>max_degree，按“非桥→异视→低质(同视优先/W/T/overlap)”删到≤cap，保护桥且不打破同视保底。
      2) 选边顺序不变：先同视保底，再同视冗余，再异视；当端点已满 cap 时尝试 swap 更优边。
      3) 回退层级（expand-W / relax-T）同样支持 swap。
    返回：二值邻接 selected 与 info 字典。
    """
    n = W.shape[0]
    assert view_labels is not None and len(view_labels) == n, "[Err] 必须提供与节点一一对应的视角标签！"
    selected = np.zeros((n, n), np.uint8)

    # 初始化已有边（来自骨干）
    G = nx.Graph(); G.add_nodes_from(range(n))
    if G_init is not None:
        for u, v, d in G_init.edges(data=True):
            if node_mask[u] and node_mask[v]:
                G.add_edge(u, v, w=float(d.get('w', W[u, v])), t=float(T[u, v]))
                selected[u, v] = selected[v, u] = 1

    gid = np.asarray(view_labels, dtype=int)
    O = overlap

    # 只在这里写一次日志头
    if edge_changes_path and not os.path.exists(edge_changes_path):
        with open(edge_changes_path, "w", encoding="utf-8") as fh:
            fh.write("# edge changes\n")

    def _log(line):
        if edge_changes_path:
            with open(edge_changes_path, "a", encoding="utf-8") as f:
                f.write(line.rstrip() + "\n")

    def _same_deg(Gx: nx.Graph, u: int) -> int:
        vu = gid[u]
        return sum(1 for t in Gx.neighbors(u) if gid[t] == vu)

    def _qual(i: int, j: int):
        same = 1 if gid[i] == gid[j] else 0
        w = float(W[i, j]); t = float(T[i, j])
        o = float(O[i, j]) if O is not None else 0.0
        return (same, w, t, o)

    def _is_bridge(u, v, br_set):
        a, b = (u, v) if u < v else (v, u)
        return (a, b) in br_set

    def _remove_edge_safe(u, v, br_set, reason: str) -> bool:
        if not G.has_edge(u, v):
            return False
        if _is_bridge(u, v, br_set):
            return False
        if gid[u] == gid[v]:
            if _same_deg(G, u) <= min_same_view or _same_deg(G, v) <= min_same_view:
                return False
        G.remove_edge(u, v)
        selected[u, v] = selected[v, u] = 0
        _log(f"[PRUNE] remove {u}-{v} reason={reason}")
        return True

    # ---- 入口轻量预裁剪（只在度>cap的节点上删冗余） ----
    def _pre_prune():
        if G.number_of_edges() == 0:
            return
        br = _bridges_nonrecursive(G)
        changed = True
        while changed:
            changed = False
            over = [u for u, d in G.degree() if d > max_degree]
            if not over:
                break
            cand = []
            for u in over:
                for v in list(G.neighbors(u)):
                    same = 1 if gid[u] == gid[v] else 0
                    key = _qual(u, v)
                    pr = (1 if _is_bridge(u, v, br) else 0,  # 0 先删（非桥）
                          same,                            # 0 先删（异视）
                          key, min(u, v), max(u, v))
                    cand.append((pr, u, v))
            cand.sort(key=lambda x: x[0])
            seen = set()
            for _, u, v in cand:
                a, b = (u, v) if u < v else (v, u)
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                if G.degree(u) <= max_degree and G.degree(v) <= max_degree:
                    continue
                if _remove_edge_safe(u, v, br, "prune_step4_pre"):
                    changed = True
                    br = _bridges_nonrecursive(G)  # 删除后刷新桥集合

    _pre_prune()

    def _cand(u: int, same_view: Optional[bool], thr_w: float, thr_t: float, thr_o: Optional[float]):
        mask = np.ones(n, dtype=bool)
        mask[u] = False
        if same_view is True:
            mask &= (gid == gid[u])
        elif same_view is False:
            mask &= (gid != gid[u])
        mask &= (W[u] >= thr_w)
        mask &= (T[u] >= thr_t)
        if (O is not None) and (thr_o is not None):
            mask &= (O[u] >= thr_o)
        idx = np.where(mask)[0]
        if idx.size == 0:
            return []
        key = np.lexsort((-(O[u, idx] if O is not None else np.zeros_like(idx)), -T[u, idx], -W[u, idx]))
        return idx[key]

    def _can_add(i, j):
        return (i != j) and (not G.has_edge(i, j)) and (G.degree(i) < max_degree) and (G.degree(j) < max_degree)

    def _add(i, j, reason: str):
        if not G.has_edge(i, j):
            G.add_edge(i, j, w=float(W[i, j]), t=float(T[i, j]))
            selected[i, j] = selected[j, i] = 1
            _log(f"[ADD] {i}-{j} reason={reason}")

    def _swap_in_if_better(endpoint: int, other: int, stage_tag: str) -> bool:
        cur = list(G.neighbors(endpoint))
        if other in cur:
            return True
        bundle = cur + [other]
        scored = sorted([(_qual(endpoint, v), v) for v in bundle], key=lambda x: x[0], reverse=True)
        keep = [v for _, v in scored[:max_degree]]
        if other not in keep:
            return False
        to_remove = [v for v in cur if v not in keep]
        if not to_remove:
            return False
        br = _bridges_nonrecursive(G)
        rm_cands = sorted([((1 if _is_bridge(endpoint, v, br) else 0,
                              1 if gid[endpoint] == gid[v] else 0,
                              _qual(endpoint, v), min(endpoint, v), max(endpoint, v)), v)
                           for v in to_remove], key=lambda x: x[0])
        for _, v in rm_cands:
            if not _remove_edge_safe(endpoint, v, br, f"swap_{stage_tag}"):
                continue
            br = _bridges_nonrecursive(G)  # 刷新桥集合
            if not G.has_edge(endpoint, other) and G.degree(endpoint) < max_degree and G.degree(other) < max_degree:
                _add(endpoint, other, f"add_swap_{stage_tag}")
                return True
        return False

    # ---- 主阈值：先同视保底，再同视冗余，再异视 ----
    active_nodes = [i for i in range(n) if node_mask[i]]
    added = 0
    failed_nodes = []

    for u in active_nodes:
        if G.degree(u) >= max_degree:
            continue
        # 同视保底
        need = max(0, min_same_view - _same_deg(G, u))
        if need > 0:
            for v in _cand(u, True, WEIGHT_THRESHOLD, TOPO_THR, OVERLAP_MIN_THR):
                if need <= 0:
                    break
                if _can_add(u, v):
                    _add(u, v, "same_min")
                    added += 1
                    need -= 1
                else:
                    if not G.has_edge(u, v):
                        if G.degree(u) >= max_degree:
                            _swap_in_if_better(u, v, "step4")
                        if not G.has_edge(u, v) and G.degree(v) >= max_degree:
                            _swap_in_if_better(v, u, "step4")
                        if G.has_edge(u, v):
                            added += 1
                            need -= 1
        # 同视冗余
        if G.degree(u) < max_degree:
            for v in _cand(u, True, WEIGHT_THRESHOLD, TOPO_THR, OVERLAP_MIN_THR):
                if G.degree(u) >= max_degree:
                    break
                if _can_add(u, v):
                    _add(u, v, "same_extra")
                    added += 1
                else:
                    if not G.has_edge(u, v):
                        if G.degree(u) >= max_degree:
                            _swap_in_if_better(u, v, "step4")
                        if not G.has_edge(u, v) and G.degree(v) >= max_degree:
                            _swap_in_if_better(v, u, "step4")
                        if G.has_edge(u, v):
                            added += 1
        # 异视
        if G.degree(u) < max_degree:
            for v in _cand(u, False, WEIGHT_THRESHOLD, TOPO_THR, OVERLAP_MIN_THR):
                if G.degree(u) >= max_degree:
                    break
                if _can_add(u, v):
                    _add(u, v, "cross_fill")
                    added += 1
                else:
                    if not G.has_edge(u, v):
                        if G.degree(u) >= max_degree:
                            _swap_in_if_better(u, v, "step4")
                        if not G.has_edge(u, v) and G.degree(v) >= max_degree:
                            _swap_in_if_better(v, u, "step4")
                        if G.has_edge(u, v):
                            added += 1

    # ---- 失败节点（主阈值后） ----
    for u in active_nodes:
        if _same_deg(G, u) < min_same_view:
            failed_nodes.append(u)

    # ---- Fallback L1: expand-W ----
    if EXPAND_TO_ALL_W and len(failed_nodes) > 0:
        for u in failed_nodes:
            need = max(0, min_same_view - _same_deg(G, u))
            if need <= 0:
                continue
            for v in _cand(u, True, EXPAND_WEIGHT_MIN, TOPO_THR, OVERLAP_MIN_THR):
                if need <= 0:
                    break
                if _can_add(u, v):
                    _add(u, v, "same_min_expandW")
                    added += 1
                    need -= 1
                else:
                    if not G.has_edge(u, v):
                        changed = False
                        if G.degree(u) >= max_degree:
                            changed |= _swap_in_if_better(u, v, "expand")
                        if not G.has_edge(u, v) and G.degree(v) >= max_degree:
                            changed |= _swap_in_if_better(v, u, "expand")
                        if changed and G.has_edge(u, v):
                            added += 1
                            need -= 1

    # ---- 失败节点（L1 后） ----
    failed_nodes = []
    for u in active_nodes:
        if _same_deg(G, u) < min_same_view:
            failed_nodes.append(u)

    # ---- Fallback L2: relax-T ----
    if RELAX_TOPO_THR is not None and RELAX_TOPO_THR > 0 and len(failed_nodes) > 0:
        w_guard = max(EXPAND_WEIGHT_MIN if EXPAND_TO_ALL_W else WEIGHT_THRESHOLD, WEIGHT_THRESHOLD)
        for u in failed_nodes:
            need = max(0, min_same_view - _same_deg(G, u))
            if need <= 0:
                continue
            for v in _cand(u, True, w_guard, RELAX_TOPO_THR, OVERLAP_MIN_THR):
                if need <= 0:
                    break
                if _can_add(u, v):
                    _add(u, v, "same_min_relaxT")
                    added += 1
                    need -= 1
                else:
                    if not G.has_edge(u, v):
                        changed = False
                        if G.degree(u) >= max_degree:
                            changed |= _swap_in_if_better(u, v, "relax")
                        if not G.has_edge(u, v) and G.degree(v) >= max_degree:
                            changed |= _swap_in_if_better(v, u, "relax")
                        if changed and G.has_edge(u, v):
                            added += 1
                            need -= 1

    # ---- 输出 selected 与 info ----
    for i, j in G.edges():
        selected[i, j] = selected[j, i] = 1

    info = {
        "added_edges": int(added),
        "failed_nodes": [int(x) for x in active_nodes if _same_deg(G, x) < min_same_view],
        "max_degree": int(max_degree),
        "min_same_view": int(min_same_view),
        "expand_to_all_w": bool(expand_to_all_w),
        "expand_weight_min": float(expand_weight_min),
        "overlap_thr": (float(overlap_thr) if overlap_thr is not None else None),
        "relax_topo_thr": float(relax_topo_thr)
    }
    return selected, info


# ================ λ2 补强（归一化拉普拉斯） ================
def _normalized_laplacian_from_graph(G: nx.Graph, n: int):
    from scipy.sparse import csr_matrix
    rows, cols, data = [], [], []
    deg = np.zeros(n, float)
    for u, v, d in G.edges(data=True):
        w = float(d.get('w', 1.0))
        rows.append(u); cols.append(v); data.append(w)
        rows.append(v); cols.append(u); data.append(w)
        deg[u] += w; deg[v] += w
    if not data:
        return csr_matrix((np.zeros(0), (np.zeros(0, int), np.zeros(0, int))), shape=(n, n)), deg
    A = csr_matrix((data, (rows, cols)), shape=(n, n))
    inv_sqrt_d = np.zeros(n, float)
    mask = deg > 0
    inv_sqrt_d[mask] = 1.0 / np.sqrt(deg[mask])
    Dinv = csr_matrix((inv_sqrt_d, (range(n), range(n))), shape=(n, n))
    I = csr_matrix((np.ones(n), (range(n), range(n))), shape=(n, n))
    L = I - Dinv @ A @ Dinv
    return L, deg


def compute_lambda2_normalized(G: nx.Graph, n: int) -> Tuple[float, np.ndarray]:
    from scipy.sparse.linalg import eigsh
    L, _ = _normalized_laplacian_from_graph(G, n)
    try:
        vals, vecs = eigsh(L, k=2, which='SM', tol=1e-3, maxiter=2000)
        order = np.argsort(vals)
        vals = vals[order]; vecs = vecs[:, order]
        lambda2 = float(vals[1]) if vals.size >= 2 else float('nan')
        fiedler = vecs[:, 1] if vecs.shape[1] >= 2 else np.zeros(n)
    except Exception as e:
        log(f"[λ2] eigsh 失败：{e}")
        return float('nan'), np.zeros(n)
    return lambda2, fiedler


def lambda2_strengthen(
        G_sel: nx.Graph, G_pool: nx.Graph, W: np.ndarray, node_mask: np.ndarray,
        max_degree: int = MAX_DEGREE,  # 最大度数约束
        target: float = LAMBDA2_TARGET, max_ratio: float = LAMBDA2_MAX_RATIO,
        recompute_freq: int = LAMBDA2_RECOMP_FREQ
) -> Tuple[int, float]:
    """λ2补强（遵守最大度数约束）"""
    n = W.shape[0]
    lambda2, vec = compute_lambda2_normalized(G_sel, n)
    if np.isnan(lambda2):
        log("[λ2] 初始 λ2 计算失败，跳过谱补强。")
        return 0, float('nan')

    node_degrees = np.zeros(n, int)
    for u, v in G_sel.edges():
        node_degrees[u] += 1
        node_degrees[v] += 1

    chosen = set((min(a, b), max(a, b)) for a, b in G_sel.edges())
    cand = []
    for i, j, d in G_pool.edges(data=True):
        if not (node_mask[i] and node_mask[j]):
            continue
        e = (min(i, j), max(i, j))
        if e in chosen:
            continue
        if node_degrees[i] < max_degree and node_degrees[j] < max_degree:
            cand.append((i, j, float(W[i, j])))

    def score_edges(vec: np.ndarray):
        scored = [((vec[i] - vec[j]) ** 2 * w, i, j, w) for i, j, w in cand]
        scored.sort(reverse=True, key=lambda x: x[0])
        return scored

    scored = score_edges(vec)
    budget = int(len(chosen) * max_ratio) if len(chosen) > 0 else 0
    added = 0
    step = 0

    ensure_dir(RESULT_DIR)
    with open(LAMBDA2_PROGRESS_CSV, "w", newline="", encoding="utf-8") as fh:
        cw = csv.writer(fh); cw.writerow(["step", "lambda2"]); cw.writerow([0, lambda2])

    while scored and added < budget and lambda2 < target:
        s, i, j, w = scored.pop(0)
        e = (min(i, j), max(i, j))
        if e in chosen:
            continue
        if node_degrees[i] >= max_degree or node_degrees[j] >= max_degree:
            continue
        G_sel.add_edge(i, j, w=float(W[i, j]))
        chosen.add(e)
        node_degrees[i] += 1
        node_degrees[j] += 1
        added += 1
        step += 1
        if (step % recompute_freq) == 0:
            lambda2, vec = compute_lambda2_normalized(G_sel, n)
            new_cand = []
            for i_c, j_c, w_c in cand:
                e_c = (min(i_c, j_c), max(i_c, j_c))
                if e_c not in chosen and node_degrees[i_c] < max_degree and node_degrees[j_c] < max_degree:
                    new_cand.append((i_c, j_c, w_c))
            cand = new_cand
            scored = score_edges(vec)
            with open(LAMBDA2_PROGRESS_CSV, "a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow([step, lambda2])

    lambda2, vec = compute_lambda2_normalized(G_sel, n)
    with open(LAMBDA2_PROGRESS_CSV, "a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([step, lambda2])

    log(f"[λ2] 新增 {added} 条；最终 λ2={lambda2:.4f}；预算={budget}；目标={target}")
    return added, lambda2


# ================ 导出 ================
def export_scn_and_matching(selected_adj: np.ndarray, node_mask: np.ndarray, W: np.ndarray):
    n = W.shape[0]
    ensure_dir(RESULT_DIR)
    scn = np.zeros((n, n), dtype=int)
    for i in range(n):
        if not node_mask[i]:
            continue
        for j in range(n):
            if not node_mask[j]:
                continue
            if selected_adj[i, j] == 1:
                scn[i, j] = 1
    pd.DataFrame(scn).to_csv(SCN_CSV, header=False, index=False, encoding="utf-8")

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if scn[i, j] == 1:
                pairs.append((i + 1, j + 1))
    df_pairs = pd.DataFrame(pairs, columns=["i", "j"])
    try:
        df_pairs.to_excel(MATCHING_XLSX, index=False)
    except Exception as e:
        log(f"[Warn] 写入 Excel 失败（{e}），退化为 CSV：matching.csv")
        df_pairs.to_csv(os.path.join(RESULT_DIR, "matching.csv"), index=False)

    kept = [i + 1 for i in range(n) if node_mask[i]]
    removed = [i + 1 for i in range(n) if not node_mask[i]]
    with open(KEPT_NODES_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(map(str, kept)))
    with open(REMOVED_NODES_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(map(str, removed)))

    log(f"[Export] SCN: {SCN_CSV}")
    log(f"[Export] matching: {MATCHING_XLSX}（或 matching.csv）")
    log(f"[Export] kept_nodes: {KEPT_NODES_TXT}  removed_nodes: {REMOVED_NODES_TXT}")


# ================ 主流程 ================
def main():
    ensure_dir(RESULT_DIR)

    # 读 W/T
    W, weight_path = try_load_weight()
    T = load_matrix_auto(TOPO_FILE, symmetrize=True)
    if T.shape != W.shape:
        raise ValueError(f"T 维度 {T.shape} 与 W 维度 {W.shape} 不一致")
    n0 = W.shape[0]
    log(f"[Step0] 图规模：n={n0}")

    # 视角标签
    view_labels = try_load_view_labels(n0, VIEW_LABELS_PATH)
    if view_labels is None:
        view_labels = np.zeros(n0, dtype=int)  # 兜底（不建议）
        step = math.ceil(n0 / GROUPS)
        for i in range(n0):
            view_labels[i] = min(i // step, GROUPS - 1)
        log(f"[Warn] 使用索引等分分组作为标签（仅兜底）")

    # overlap（可选）
    overlap = try_load_overlap(n0, OVERLAP_CSV)
    
    # 剪节点（设施选址 / 子模覆盖）
    if DO_PRUNE and KEEP_RATIO < 1.0:
        if PRUNE_KEEP_NADIR_DEL_OBLIQUE:
            assert view_labels is not None, "[Err] 需要视角标签以识别正射/倾斜"
            node_mask = _compute_node_mask_with_nadir_guard(
                W=W, T=T, view_labels=view_labels,
                keep_ratio=KEEP_RATIO, topo_thr=TOPO_THR, nadir_labels=NADIR_LABELS
            )
            log(f"[Step0] 视角删点（正射保护）：保留 {int(node_mask.sum())}/{n0}，正射={int(np.isin(view_labels, list(NADIR_LABELS)).sum())} 全保留")
        else:
            log_lines = []
            if AUTO_STOP_PRUNE:
                keep_idx, remove_idx = facility_location_prune_autostop(
                    W=W, T=T, view_labels=view_labels, nadir_labels=NADIR_LABELS,
                    topo_thr=TOPO_THR, self_utility=SELF_UTILITY,
                    gain_stop=GAIN_STOP, gain_stop_rel=GAIN_STOP_REL,
                    min_kept=MIN_KEPT, patience=PATIENCE, log_lines=log_lines,
                )
            else:
                keep_idx, remove_idx = facility_location_prune(
                    W=W, T=T,
                    keep_ratio=KEEP_RATIO,
                    groups=GROUPS if view_labels is None else int(view_labels.max() + 1),
                    group_keep_ratio=KEEP_RATIO,
                    thr=WEIGHT_THRESHOLD,
                    use_celf=True,
                self_utility=0.0,
        verbose=False
    )
            with open(os.path.join(RESULT_DIR, 'autostop_prune_log.txt'), 'w', encoding='utf-8') as _f:
                _f.write('\n'.join(map(str, log_lines)))
            node_mask = np.zeros(n0, dtype=bool)
            node_mask[keep_idx] = True
            if CONNECTIVITY_GUARD:
                node_mask = enforce_nadir_attachment(
                    node_mask=node_mask,
                    view_labels=view_labels,
                    T=T, W=W,
                    result_dir=Path(RESULT_DIR),
                    nadir_labels=NADIR_LABELS,
                    k=NADIR_ATTACH_K,
                    t_thr=CG_TOPO_THR, w_thr=CG_WEIGHT_THR,
                    mode=NADIR_ATTACH_MODE,
                    relax_steps=tuple(CG_RELAX_STEPS),
                    add_budget_ratio=CG_ADD_BUDGET_RATIO,
                log_file=CG_LOG_FILE,
    )
            log(f"[Step0] 设施选址删节点：保留 {int(node_mask.sum())}/{n0}")
    else:
        node_mask = np.ones(n0, dtype=bool)
        log("[Step0] 不进行剪节点（KEEP_RATIO=1.0 或 DO_PRUNE=False）")
    # 写出删/留清单
    if STRICT_GUARD_AT_EXPORT and (view_labels is not None):
        try:
            node_mask = _compute_node_mask_with_nadir_guard(
                W=W, T=T, view_labels=view_labels,
                keep_ratio=KEEP_RATIO, topo_thr=TOPO_THR, nadir_labels=NADIR_LABELS
            )
            log("[Guard] 导出前已再次强制保护正射并按 KEEP_RATIO 重平衡（只调整倾斜）。")
        except Exception as _e:
            log(f"[Guard] 最终保护失败：{_e}（按当前 node_mask 导出）")

    with open(KEPT_NODES_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(str(i + 1) for i in range(n0) if node_mask[i]))
    with open(REMOVED_NODES_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(str(i + 1) for i in range(n0) if not node_mask[i]))

# ===== Step2: 候选图 =====
    log("[Step2] 构建候选图 ...")
    t2 = time.time()
    G_full = build_graph_from_weight_masked(W, T, node_mask, WEIGHT_THRESHOLD)
    log(f"[Step2] 候选图：|V|={G_full.number_of_nodes()} |E|={G_full.number_of_edges()} 用时 {time.time() - t2:.2f}s")

    # ===== Step3: DF ∪ MST-bridges =====
    log("[Step3] 构建骨干（DF ∪ MST-bridges） ...")
    t3 = time.time()
    if G_full.number_of_edges() == 0:
        G_sp = nx.Graph(); G_sp.add_nodes_from(G_full.nodes())
        df_edges, bridges = 0, 0
    else:
        G_sp, df_edges, bridges = build_backbone_df_union_mst(G_full, W, alpha_df=ALPHA_DF)
    log(f"[Step3] DF保留：{df_edges}，桥接(MST)新增：{bridges}，骨干总边：{G_sp.number_of_edges()} 用时 {time.time() - t3:.2f}s")

    # ===== Step4: 新的视角约束选边（本次仅改这里） =====
    log(f"[Step4] 视角约束选边（总度数≤{MAX_DEGREE}，同视角≥{MIN_SAME_VIEW}） ...")
    t4 = time.time()
    G_init = nx.Graph(); G_init.add_nodes_from(G_sp.nodes())
    for u, v, d in G_sp.edges(data=True):
        if node_mask[u] and node_mask[v]:
            G_init.add_edge(u, v, w=float(W[u, v]))

    selected_adj, sel_info = select_edges_new_constraints(
        W=W, T=T, node_mask=node_mask, view_labels=view_labels,
        G_init=G_init, overlap=overlap,
        weight_base_thr=WEIGHT_THRESHOLD,
        expand_to_all_w=EXPAND_TO_ALL_W,
        expand_weight_min=EXPAND_WEIGHT_MIN,
        overlap_thr=OVERLAP_MIN_THR,
        max_degree=MAX_DEGREE,
        min_same_view=MIN_SAME_VIEW,
        relax_topo_thr=RELAX_TOPO_THR,
        edge_changes_path=EDGE_CHANGES_TXT
    )
    log(f"[Step4] 新增边：{sel_info['added_edges']}；未满足节点：{len(sel_info['failed_nodes'])} 用时 {time.time() - t4:.2f}s")

    # 生成 G_sel 供 λ2 使用
    G_sel = nx.Graph(); G_sel.add_nodes_from([i for i in range(n0) if node_mask[i]])
    for i in range(n0):
        if not node_mask[i]:
            continue
        for j in range(i + 1, n0):
            if not node_mask[j]:
                continue
            if selected_adj[i, j] == 1:
                G_sel.add_edge(i, j, w=float(W[i, j]))

    # ===== Step5: λ2 补强（候选池=G_full，遵守度数约束） =====
    log("[Step5] 归一化拉普拉斯 λ2 谱补强（遵守度数约束） ...")
    t5 = time.time()
    try:
        added_lambda2, lambda2_final = lambda2_strengthen(
            G_sel, G_full, W, node_mask,
            max_degree=MAX_DEGREE,
            target=LAMBDA2_TARGET,
            max_ratio=LAMBDA2_MAX_RATIO,
            recompute_freq=LAMBDA2_RECOMP_FREQ
        )
        for u, v in G_sel.edges():
            selected_adj[u, v] = selected_adj[v, u] = 1
    except Exception as e:
        log(f"[λ2] 补强失败：{e}")
        added_lambda2, lambda2_final = 0, float('nan')
    log(f"[Step5] λ2新增：{added_lambda2}；最终λ2={lambda2_final} 用时 {time.time() - t5:.2f}s")

    # ===== 旧回填（关闭） =====
    if DISABLE_OLD_BACKFILL:
        log("[Step5-old] 旧回填已关闭，使用 λ2 补强替代。")

    # ===== Step7: 导出 =====
    log("[Step7] 导出 SCN / matching / 节点清单 ...")
    export_scn_and_matching(selected_adj, node_mask, W)

    # ===== Step8: 报告 =====
    log("[Step8] 写出报告 ...")
    report = {
        "n": int(n0),
        "weight_path": weight_path,
        "topo_path": TOPO_FILE,
        "view_labels_path": VIEW_LABELS_PATH,
        "overlap_path": (OVERLAP_CSV if overlap is not None else None),
        "step2_candidate_edges": int(G_full.number_of_edges()),
        "step3_df_edges": int(df_edges),
        "step3_mst_bridges_added": int(bridges),
        "step3_backbone_edges": int(G_sp.number_of_edges()),
        "step4_added": int(sel_info["added_edges"]),
        "step4_failed_nodes_count": len(sel_info["failed_nodes"]),
        "step5_lambda2_added": int(added_lambda2),
        "lambda2_final": float(lambda2_final) if not np.isnan(lambda2_final) else None,
        "lambda2_target": float(LAMBDA2_TARGET),
        "outputs": {
            "SCN_CSV": SCN_CSV,
            "MATCHING_XLSX": MATCHING_XLSX,
            "EDGE_CHANGES_TXT": EDGE_CHANGES_TXT,
            "LAMBDA2_PROGRESS_CSV": LAMBDA2_PROGRESS_CSV,
            "KEPT_NODES_TXT": KEPT_NODES_TXT,
            "REMOVED_NODES_TXT": REMOVED_NODES_TXT
        },
        "params": {
            "WEIGHT_THRESHOLD": float(WEIGHT_THRESHOLD),
            "TOPO_THR": float(TOPO_THR),
            "RELAX_TOPO_THR": float(RELAX_TOPO_THR),
            "ALPHA_DF": float(ALPHA_DF),
            "MAX_DEGREE": int(MAX_DEGREE),
            "MIN_SAME_VIEW": int(MIN_SAME_VIEW),
            "EXPAND_TO_ALL_W": bool(EXPAND_TO_ALL_W),
            "EXPAND_WEIGHT_MIN": float(EXPAND_WEIGHT_MIN),
            "OVERLAP_MIN_THR": float(OVERLAP_MIN_THR),
            "LAMBDA2_TARGET": float(LAMBDA2_TARGET),
            "LAMBDA2_MAX_RATIO": float(LAMBDA2_MAX_RATIO),
            "LAMBDA2_RECOMP_FREQ": int(LAMBDA2_RECOMP_FREQ),
            "BACKBONE_KNN_K": int(BACKBONE_KNN_K),
            "BACKBONE_MIN_DEG": int(BACKBONE_MIN_DEG),
        }
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    log(f"[Done] 全流程完成。报告：{REPORT_JSON}")


# ================== Helpers: connectivity guard & autostop CELF ==================
def _bool_adj(T, W, t_thr, w_thr):
    """布尔邻接：仅用于‘能否挂上’判定。"""
    A = (T >= t_thr) & (W >= w_thr)
    np.fill_diagonal(A, False)
    return np.logical_or(A, A.T)

def _write_guard_log(result_dir: Path, lines: List[str], log_name: str = "node_connect_guard.txt"):
    p = Path(result_dir) / log_name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for ln in lines:
            f.write(str(ln).rstrip("\n") + "\n")

def enforce_nadir_attachment(
    node_mask,
    view_labels,
    T, W,
    result_dir: Path,
    nadir_labels = {0},
    k: int = 1,
    t_thr: float = 0.30,
    w_thr: float = 0.05,
    mode: str = "drop",
    relax_steps = ((0.25, 0.03),),
    add_budget_ratio: float = 0.03,
    log_file: str = "node_connect_guard.txt"
):
    n = len(node_mask)
    idx_all = np.arange(n)
    nadir_idx = idx_all[np.isin(view_labels, list(nadir_labels))]
    oblq_idx  = np.setdiff1d(idx_all, nadir_idx, assume_unique=True)
    keep_idx  = idx_all[node_mask]
    keep_set  = set(keep_idx)
    oblq_keep = np.array(sorted(keep_set.intersection(oblq_idx)))

    logs: List[str] = []
    logs.append(f"[Guard] keep_total={len(keep_set)}, nadir_keep={len(set(keep_idx).intersection(nadir_idx))}, oblique_keep={len(oblq_keep)}")
    if oblq_keep.size == 0:
        _write_guard_log(result_dir, logs, log_file)
        return node_mask

    def _bad_oblique(tthr, wthr):
        A = _bool_adj(T, W, tthr, wthr)
        deg = A[np.ix_(oblq_keep, nadir_idx)].sum(axis=1)
        bad_mask = (np.asarray(deg).ravel() < k)
        return set(oblq_keep[bad_mask])

    bad = _bad_oblique(t_thr, w_thr)
    logs.append(f"[Guard] initial_bad={len(bad)} (k={k}, thr=({t_thr},{w_thr}))")

    if bad and mode == "relax":
        for (t2, w2) in relax_steps:
            bad2 = _bad_oblique(t2, w2)
            logs.append(f"[Guard] relax thr=({t2},{w2}) -> bad={len(bad2)}")
            bad = bad2
            if not bad:
                break

    if bad and mode == "drop":
        for u in sorted(bad):
            node_mask[u] = False
        logs.append(f"[Guard] drop {len(bad)} oblique(s) cannot attach to nadir (kept={node_mask.sum()})")

    elif bad and mode == "add":
        A = _bool_adj(T, W, t_thr, w_thr)
        not_keep = np.setdiff1d(idx_all, np.where(node_mask)[0], assume_unique=True)

        def _score_connector(v, o):
            w_on_o = W[o, v]; t_on_o = T[o, v]
            w_on_n = W[v, nadir_idx].max(initial=0.0)
            t_on_n = T[v, nadir_idx].max(initial=0.0)
            return (1.0 - 0.5*(w_on_o + w_on_n)) + (1.0 - 0.5*(t_on_o + t_on_n))

        budget = int(np.ceil(add_budget_ratio * len(keep_set)))
        added = set()
        for o in sorted(bad):
            if budget <= 0: break
            cand = [v for v in not_keep if (A[o, v] and A[v, nadir_idx].any()) and (v not in added)]
            if not cand: continue
            best = min(cand, key=lambda v: _score_connector(v, o))
            node_mask[best] = True
            added.add(best); budget -= 1
            logs.append(f"[Guard] add connector {best+1} (1-based) for oblique {o+1} (1-based)")

        new_bad = _bad_oblique(t_thr, w_thr)
        still_bad = sorted(new_bad)
        if still_bad:
            for u in still_bad:
                node_mask[u] = False
            logs.append(f"[Guard] after add-connectors, drop residual {len(still_bad)} oblique(s)")

    elif bad:
        logs.append(f"[Guard][WARN] unknown mode={mode}, no action on {len(bad)} bad oblique(s)")

    keep_idx2 = np.where(node_mask)[0]
    ob2 = sorted(set(keep_idx2).intersection(oblq_idx))
    bad_final = set()
    if len(ob2) > 0:
        A_final = _bool_adj(T, W, t_thr, w_thr)
        deg2 = A_final[np.ix_(np.array(ob2), nadir_idx)].sum(axis=1)
        bad_final = set(np.array(ob2)[(np.asarray(deg2).ravel() < k)])
    logs.append(f"[Guard] final_keep={len(keep_idx2)}, final_oblique_keep={len(ob2)}, final_bad={len(bad_final)}")
    if bad_final:
        logs.append("[Guard][FATAL] still has unattached oblique(s) after guard; they should have been removed.")

    _write_guard_log(result_dir, logs, log_file)
    return node_mask

class _CELFItem:
    __slots__ = ("neg_gain", "node", "last_it")
    def __init__(self, neg_gain: float, node: int, last_it: int):
        self.neg_gain = neg_gain
        self.node = node
        self.last_it = last_it
    def __lt__(self, other):
        return self.neg_gain < other.neg_gain

def facility_location_prune_autostop(
    W,
    T,
    view_labels: Optional[np.ndarray] = None,
    nadir_labels: set = {0},
    topo_thr: float = 0.50,
    self_utility: float = 0.0,
    gain_stop: float = 1e-5,
    gain_stop_rel: float = 0.01,
    min_kept: int = 0,
    patience: int = 2,
    log_lines: Optional[List[str]] = None,
):
    n = W.shape[0]
    M = (T >= topo_thr)
    np.fill_diagonal(M, True)
    val = np.full(n, float(self_utility), dtype=float)

    S_mask = np.zeros(n, dtype=bool)
    if view_labels is not None:
        nadir_idx = np.where(np.isin(view_labels, list(nadir_labels)))[0]
        S_mask[nadir_idx] = True
        if nadir_idx.size > 0:
            W_on_nadir = np.where(M[:, nadir_idx], W[:, nadir_idx], -np.inf)
            best_on_nadir = np.nanmax(W_on_nadir, axis=1)
            best_on_nadir[np.isneginf(best_on_nadir)] = -np.inf
            val = np.maximum(val, np.where(np.isfinite(best_on_nadir), best_on_nadir, val))

    cand = np.where(~S_mask)[0]

    def recompute_gain(j: int) -> float:
        s = W[:, j]; mask = M[:, j]
        if not np.any(mask):
            return 0.0
        dv = s[mask] - val[mask]
        pos = dv[dv > 0.0]
        return float(pos.sum()) if pos.size else 0.0

    heap = []
    init_gains = np.zeros(cand.size, dtype=float)
    for j in cand:
        g = recompute_gain(j)
        heapq.heappush(heap, _CELFItem(neg_gain=-g, node=j, last_it=-1)) if g > 0.0 else None
        init_gains[cand.tolist().index(j)] = g
    base_gain = float(init_gains.max()) if init_gains.size else 0.0
    if log_lines is not None:
        log_lines.append(f"[AutoStop] init: base_gain={base_gain:.6g}, cand_pos={np.sum(init_gains>0)}")

    it = 0
    low_gain_streak = 0

    def apply_select(j: int):
        nonlocal val
        mask = M[:, j]; s = W[:, j]
        newv = val.copy(); newv[mask] = np.maximum(val[mask], s[mask])
        val = newv; S_mask[j] = True

    while heap:
        top = heapq.heappop(heap); j = top.node
        if S_mask[j]: continue
        if top.last_it == it:
            apply_select(j); it += 1; low_gain_streak = 0; continue

        g_true = recompute_gain(j)
        too_low_abs = (g_true <= gain_stop)
        too_low_rel = (base_gain > 0.0) and (g_true <= gain_stop_rel * base_gain)
        if (too_low_abs or too_low_rel) and (S_mask.sum() >= min_kept):
            low_gain_streak += 1
            if log_lines is not None:
                log_lines.append(f"[AutoStop] low_gain g={g_true:.6g}, streak={low_gain_streak}/{patience}, kept={S_mask.sum()}")
            if low_gain_streak >= patience:
                break
        else:
            low_gain_streak = 0

        if g_true > 0.0:
            heapq.heappush(heap, _CELFItem(neg_gain=-g_true, node=j, last_it=it))

    keep_idx = np.where(S_mask)[0]
    remove_idx = np.where(~S_mask)[0]
    if log_lines is not None:
        log_lines.append(f"[AutoStop] done: kept={keep_idx.size}, removed={remove_idx.size}")
    return keep_idx, remove_idx
# ================== End Helpers ==================

if __name__ == "__main__":
    main()