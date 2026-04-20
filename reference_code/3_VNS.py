#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
程序3: G²-VNS + SA-CTA 多无人机协同任务分配与路径规划

新增：
- Symmetry-Aware Collaborative Task Allocation (SA-CTA):
  1) 以 'body','left_wing','right_wing','tail' 四个部件为任务簇
  2) 用 PuLP 建立 4×4 MILP 做首次任务分配（含负载均衡）
  3) 加入 Monte Carlo 噪声鲁棒性，取众数方案
  4) 用协同 VNS（基于 swap 的邻域）在分配空间上做轻量局部搜索

原有功能：
1. 【第一阶段】G²-VNS：几何引导 + 对称大邻域搜索 → 超短有序视点序列
2. 【第二阶段】B样条 / Minimum-snap / Dubins 三种轨迹生成 + 可视化对比
3. 【输出格式】allocated_paths.npz 中同时保存：
   - 旧格式：uav_k_path / uav_k_directions / uav_k_part（兼容老脚本）
   - 新格式：uav_k（dict），其中 path 为 minimum-snap 曲线，供程序4 使用

输入：data/processed/optimized_viewpoints.npz
输出：
- data/processed/allocated_paths.npz（程序4 + 数据集构建脚本使用）
- data/output/path_planning_results_en/zh.png/pdf（顶刊级插图）
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from pathlib import Path
import warnings
from scipy.spatial import KDTree
from scipy.interpolate import splprep, splev, CubicSpline
from sklearn.decomposition import PCA
import time
import random
from collections import defaultdict
import itertools

warnings.filterwarnings('ignore', category=UserWarning)

# ============================== 常量与全局配置 ==============================

DUBINS_RADIUS = 1.0

PARTS = ["body", "left_wing", "right_wing", "tail"]
PART_TO_IDX = {p: i for i, p in enumerate(PARTS)}
IDX_TO_PART = {i: p for i, p in enumerate(PARTS)}

# 左右翼镜像矩阵
MIRROR_MATRIX = np.diag([1.0, -1.0, 1.0])

# 四架 UAV 的起始点（简单固定阵型）
UAV_STARTS = np.array([
    [0.0, 0.0, 0.0],
    [1.5, 0.0, 0.0],
    [-1.5, 0.0, 0.0],
    [0.0, 1.5, 0.0],
], dtype=float)

UAV_SPEED = 5.0  # m/s，用于估算飞行时间

INTERFERENCE_THRESHOLD = 0.5  # m
SYM_THRESHOLD = 0.05          # m

# 尝试导入 PuLP
try:
    import pulp
    HAS_PULP = True
except ImportError:
    HAS_PULP = False
    print("[警告] 未检测到 PuLP 库，将在 SA-CTA 中使用穷举分配代替 MILP。"
          "请安装 pulp 以启用 MILP: pip install pulp")

# ============================== Dubins & 轨迹工具 ==============================

def sequencing_cost(p1, h1, p2, h2, alpha=0.15):
    """
    排序阶段专用代价：欧氏距离为主 + 小比例朝向对齐奖励
    alpha=0.15 是常见经验值
    """
    euclidean = np.linalg.norm(p2 - p1)
    if euclidean < 1e-6:
        return 0.0

    dir_to = (p2 - p1) / euclidean
    alignment = np.dot(h1, dir_to)  # 越接近1越好
    turn_penalty = alpha * euclidean * (1.0 - alignment)
    return euclidean + turn_penalty

def path_sequencing_length(path, directions):
    if len(path) < 2:
        return 0.0
    return sum(
        sequencing_cost(path[i], directions[i], path[i+1], directions[i+1])
        for i in range(len(path)-1)
    )

def create_bspline_path(waypoints, num_points=100, smoothing=0.05):
    """普通 3D B 样条，用于对比和可视化"""
    if len(waypoints) < 4:
        t = np.linspace(0, 1, num_points)
        return waypoints[0] + t[:, None] * (waypoints[-1] - waypoints[0])
    tck, u = splprep(
        [waypoints[:, 0], waypoints[:, 1], waypoints[:, 2]],
        s=smoothing, k=3
    )
    u_new = np.linspace(0, 1, num_points)
    return np.column_stack(splev(u_new, tck))

def minimum_snap_trajectory(waypoints, num_points=100):
    """
    伪 minimum-snap：弧长参数 + 三次样条，工程上足够光滑、长度较短
    """
    if len(waypoints) < 2:
        return waypoints
    dists = np.zeros(len(waypoints))
    for i in range(1, len(waypoints)):
        dists[i] = dists[i-1] + np.linalg.norm(waypoints[i] - waypoints[i-1])
    if dists[-1] < 1e-8:
        return waypoints
    t = dists / dists[-1]
    cs = [CubicSpline(t, waypoints[:, i], bc_type='natural') for i in range(3)]
    t_new = np.linspace(0, 1, num_points)
    return np.column_stack([cs[i](t_new) for i in range(3)])

# ===== 新增：沿路径计算方向 & 简单统计（给程序4用） ===========================

def compute_directions_from_path(path):
    """
    给连续曲线（如 minimum-snap）计算切向方向向量，用于程序4中方向插值。
    """
    n = len(path)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    dirs = np.zeros_like(path, dtype=np.float32)
    default_dir = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    for i in range(n - 1):
        v = path[i+1] - path[i]
        norm = np.linalg.norm(v)
        if norm > 1e-6:
            dirs[i] = v / norm
        else:
            dirs[i] = dirs[i-1] if i > 0 else default_dir
    dirs[-1] = dirs[-2] if n > 1 else default_dir
    return dirs

def compute_path_statistics_basic(path):
    """
    简化版统计，用于给程序4做“初始长度/能量”基准：
    - total_distance
    - turn_count（>30°转弯次数）
    - energy_estimate = 0.1*长度 + 0.5*转弯 + 0.2*高度变化
    """
    if len(path) < 2:
        return {
            "total_distance": 0.0,
            "turn_count": 0,
            "energy_estimate": 0.0,
        }

    # 距离
    deltas = path[1:] - path[:-1]
    seg_lengths = np.linalg.norm(deltas, axis=1)
    total_distance = float(np.sum(seg_lengths))

    # 转弯和角度
    turn_count = 0
    angles = []
    for i in range(1, len(path) - 1):
        v1 = path[i] - path[i-1]
        v2 = path[i+1] - path[i]
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        cos_ang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        ang = np.arccos(cos_ang)
        angles.append(ang)
        if ang > np.pi / 6:  # >30°
            turn_count += 1

    # 高度变化
    height_changes = float(np.sum(np.abs(path[1:, 2] - path[:-1, 2])))

    energy_estimate = float(0.1 * total_distance +
                            0.5 * turn_count +
                            0.2 * height_changes)

    return {
        "total_distance": total_distance,
        "turn_count": int(turn_count),
        "energy_estimate": energy_estimate,
    }

# ============================== G²-VNS 核心 ==============================

def geometric_initial_order(points, part_name):
    n = len(points)
    order = np.arange(n)

    if part_name == "body":
        center = points.mean(axis=0)
        centered = points - center
        pca = PCA(n_components=1).fit(centered)
        proj = centered @ pca.components_[0].T
        order = np.argsort(-proj)  # 尾 → 头

    elif part_name in ["left_wing", "right_wing"]:
        center = points.mean(axis=0)
        centered = points - center
        root_idx = np.argmin(np.abs(centered[:, 1]))
        root = centered[root_idx]
        dist_to_root = np.linalg.norm(centered - root, axis=1)
        order = np.lexsort((dist_to_root, centered[:, 2]))
        if "right" in part_name:
            order = order[::-1]

    elif part_name == "tail":
        order = np.lexsort((points[:, 0], points[:, 2]))

    return order

def build_symmetry_map(left_pts, right_pts, threshold=0.6):
    left_flip = left_pts.copy()
    left_flip[:, 1] *= -1
    tree = KDTree(left_flip)
    dists, idx = tree.query(right_pts)
    mapping = {i: j for i, (d, j) in enumerate(zip(dists, idx)) if d < threshold}
    return mapping

def two_opt_polish(points, directions, order, max_rounds=50):
    best = order.copy()
    best_len = path_sequencing_length(points[best], directions[best])
    n = len(best)
    for _ in range(max_rounds):
        improved = False
        for i in range(n - 5):
            for j in range(i + 5, n):
                candidate = best.copy()
                candidate[i+1:j+1] = candidate[i+1:j+1][::-1]
                length = path_sequencing_length(points[candidate], directions[candidate])
                if length + 1e-9 < best_len:
                    best = candidate
                    best_len = length
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return best

def ultra_quality_initial_solution(points, directions, part_name, sym_map=None, left_order=None):
    """几何+贪婪+2-opt 初始解"""
    order = geometric_initial_order(points, part_name)
    fixed = [order[0]]
    remaining = set(order[1:])
    while remaining:
        last = points[fixed[-1]]
        last_dir = directions[fixed[-1]]
        cand = list(remaining)
        costs = [
            sequencing_cost(last, last_dir, points[i], directions[i])
            for i in cand
        ]
        next_idx = cand[int(np.argmin(costs))]
        fixed.append(next_idx)
        remaining.remove(next_idx)
    order = np.array(fixed)

    if part_name == "right_wing" and sym_map is not None and left_order is not None:
        inv = {l: r for r, l in sym_map.items()}
        mirrored = []
        for l_idx in list(left_order):
            if l_idx in inv:
                mirrored.append(inv[l_idx])
        if len(mirrored) == len(order):
            order = np.array(mirrored)

    order = two_opt_polish(points, directions, order)
    return order

# 6种大邻域（精简高效版）
def get_neighbors(order, points, directions, k, symmetry_map=None):
    n = len(order)
    candidates = []

    if k == 0:  # Wing-Sweep
        for start in range(0, n-10, 5):
            for size in [6, 8, 10]:
                for shift in [-4, -2, 2, 4]:
                    if start+shift < 0 or start+size+shift > n:
                        continue
                    new_o = order.copy()
                    block = new_o[start:start+size]
                    new_o = np.delete(new_o, range(start, start+size))
                    new_o = np.insert(new_o, start+shift, block)
                    candidates.append(new_o)

    elif k == 1:  # Helical-Block
        for size in [5, 7, 9]:
            for start in range(0, n-size+1, 4):
                for shift in [-8, -4, 4, 8]:
                    pos = start + shift
                    if pos < 0 or pos + size > n:
                        continue
                    new_o = order.copy()
                    block = new_o[start:start+size]
                    new_o = np.delete(new_o, range(start, start+size))
                    new_o = np.insert(new_o, pos, block)
                    candidates.append(new_o)

    elif k == 2 and symmetry_map:  # Symmetry-Swap（仅右翼）
        new_o = order.copy()
        for r_idx, l_idx in symmetry_map.items():
            if r_idx < n and l_idx < len(order):
                new_o[r_idx] = order[l_idx]
        if not np.array_equal(new_o, order):
            candidates.append(new_o)

    elif k == 3:  # 2-opt
        for i in range(n - 5):
            for j in range(i + 5, n):
                new_o = order.copy()
                new_o[i+1:j+1] = new_o[i+1:j+1][::-1]
                candidates.append(new_o)

    elif k == 4:  # Regret-3 Removal & Reinsert
        if n < 12:
            return candidates

        def dubins_segment_length(p1, h1, p2, h2):
            return np.linalg.norm(p2 - p1)

        costs = []
        p = points[order]
        d = directions[order]
        for i in range(n):
            prev = (i-1) % n
            nxt = (i+1) % n
            cost = dubins_segment_length(p[prev], d[prev], p[i], d[i]) + \
                   dubins_segment_length(p[i], d[i], p[nxt], d[nxt])
            costs.append(cost)
        remove = np.argsort(costs)[-3:]
        remain = [i for i in range(n) if i not in remove]
        new_o = order[remain].copy()
        for idx in sorted(remove, reverse=True):
            pt = points[order[idx]]
            dr = directions[order[idx]]
            pos_costs = []
            for pos in range(len(new_o)+1):
                prv = new_o[pos-1] if pos > 0 else new_o[-1]
                nxt = new_o[pos] if pos < len(new_o) else new_o[0]
                cost = dubins_segment_length(points[prv], directions[prv], pt, dr) + \
                       dubins_segment_length(pt, dr, points[nxt], dr)
                pos_costs.append((cost, pos))
            pos_costs.sort()
            new_o = np.insert(new_o, pos_costs[0][1], order[idx])
        candidates.append(new_o)

    return candidates[:1500]

def g2_vns_sequencing(points, directions, part_name, symmetry_map=None, left_order=None):
    order = ultra_quality_initial_solution(points, directions, part_name, symmetry_map, left_order)
    best_order = order.copy()
    best_len = path_sequencing_length(points[order], directions[order])

    stagnant = 0
    for iter_no in range(1000):
        k = (iter_no // 70) % 5
        candidates = get_neighbors(best_order, points, directions, k, symmetry_map)
        random.shuffle(candidates)

        improved = False
        for cand in candidates:
            length = path_sequencing_length(points[cand], directions[cand])
            if length + 1e-5 < best_len:
                best_order = cand
                best_len = length
                improved = True
                break

        stagnant = 0 if improved else stagnant + 1
        if stagnant > 100:
            break

    return best_order, best_len

# ============================== SA-CTA: 任务簇建模与指标 ==============================

def compute_part_clusters(viewpoints_dict):
    """
    将每个部件视作一个任务簇，计算：
    - num_viewpoints
    - centroid
    - avg_dist_to_centroid
    - path_length_est（简单估计）
    - energy_est（与 path_length_est 相同，用作 cost 代理）
    """
    part_info = {}
    for part in PARTS:
        pts = np.asarray(viewpoints_dict.get(part, np.zeros((0, 3))))
        if pts.size == 0:
            # 允许为空，但给一个极小值避免除零
            centroid = np.zeros(3, dtype=float)
            num = 0
            avg_dist = 0.0
            path_len = 0.0
            energy = 0.0
        else:
            centroid = pts.mean(axis=0)
            num = pts.shape[0]
            dists = np.linalg.norm(pts - centroid, axis=1)
            avg_dist = float(dists.mean()) if num > 0 else 0.0
            path_len = float(num * avg_dist)
            energy = path_len  # 简单设为相同的 proxy

        part_info[part] = {
            "num_viewpoints": num,
            "centroid": centroid,
            "avg_dist": avg_dist,
            "path_length_est": path_len,
            "energy_est": energy,
        }
    return part_info

def compute_symmetry_error(left_pts, right_pts):
    """
    左右翼对称误差：将右翼点镜像到 y 轴对称位置后，
    做双向最近邻距离的平均。
    """
    left_pts = np.asarray(left_pts)
    right_pts = np.asarray(right_pts)
    if left_pts.size == 0 or right_pts.size == 0:
        return 0.0
    mirrored_right = right_pts.copy()
    mirrored_right[:, 1] *= -1.0

    tree_r = KDTree(mirrored_right)
    d1, _ = tree_r.query(left_pts)
    tree_l = KDTree(left_pts)
    d2, _ = tree_l.query(mirrored_right)

    sym_err = 0.5 * (d1.mean() + d2.mean())
    return float(sym_err)

def compute_interference_penalty(part_info):
    """
    用各部件质心的最小近邻距离作为干扰指标：
    - min_neighbor_dist
    - penalty = max(0, THRESHOLD - min_neighbor_dist)
    """
    centroids = np.stack([part_info[p]["centroid"] for p in PARTS], axis=0)
    if centroids.shape[0] < 2:
        return 0.0, 0.0
    tree = KDTree(centroids)
    dists, idx = tree.query(centroids, k=2)
    min_neighbor_dist = float(np.min(dists[:, 1]))
    penalty = max(0.0, INTERFERENCE_THRESHOLD - min_neighbor_dist)
    return penalty, min_neighbor_dist

# ============================== SA-CTA: MILP 求解（PuLP） ==============================

def solve_sa_cta_milp(cost_matrix, part_info, sigma=0.1, num_runs=10):
    """
    使用 PuLP 建立 MILP + 带高斯噪声的 Monte Carlo 鲁棒求解。
    cost_matrix: [4,4]，C[i,j] = num_vp_j * dist(start_i, centroid_j) + 0.5 * energy_j
    返回：最常出现并且基础成本最低的分配 {uav_id: part_name}, max_load 估计
    """
    n_uav = len(UAV_STARTS)
    n_parts = len(PARTS)
    num_vps = np.array([part_info[p]["num_viewpoints"] for p in PARTS], dtype=float)
    C = np.asarray(cost_matrix, dtype=float)

    if not HAS_PULP:
        # 回退：对 4! 个排列穷举，直接用 determinisitc C 选最优
        best_perm = None
        best_cost = float("inf")
        for perm in itertools.permutations(range(n_parts)):
            total = 0.0
            loads = []
            for i in range(n_uav):
                j = perm[i]
                total += C[i, j]
                loads.append(num_vps[j])
            max_load = max(loads) if loads else 0.0
            base_cost = total + 0.3 * max_load
            if base_cost < best_cost:
                best_cost = base_cost
                best_perm = perm
        allocation = {i: IDX_TO_PART[j] for i, j in enumerate(best_perm)}
        max_load = max(num_vps[list(best_perm)]) if best_perm is not None else 0.0
        return allocation, max_load

    stats = defaultdict(lambda: {"count": 0, "base_costs": [], "max_loads": []})
    rng = np.random.default_rng(42)

    for _ in range(num_runs):
        C_noisy = C + rng.normal(0.0, sigma, size=C.shape)

        # MILP
        prob = pulp.LpProblem("SA_CTA", pulp.LpMinimize)
        x = pulp.LpVariable.dicts(
            "x",
            (range(n_uav), range(n_parts)),
            lowBound=0,
            upBound=1,
            cat=pulp.LpBinary,
        )
        max_load = pulp.LpVariable("max_load", lowBound=0)

        # 每个 UAV 恰好一个部件
        for i in range(n_uav):
            prob += pulp.lpSum(x[i][j] for j in range(n_parts)) == 1

        # 每个部件恰好分给一个 UAV
        for j in range(n_parts):
            prob += pulp.lpSum(x[i][j] for i in range(n_uav)) == 1

        # 负载约束：sum num_vps_j * x_ij <= max_load
        for i in range(n_uav):
            prob += pulp.lpSum(num_vps[j] * x[i][j] for j in range(n_parts)) <= max_load

        # 左右翼不能落在同一 UAV（在“每 UAV 仅1任务”的约束下是冗余，但写上更清晰）
        left_idx = PART_TO_IDX["left_wing"]
        right_idx = PART_TO_IDX["right_wing"]
        for i in range(n_uav):
            prob += x[i][left_idx] + x[i][right_idx] <= 1

        # 目标：sum C_noisy[i,j]*x_ij + 0.3*max_load
        prob += pulp.lpSum(C_noisy[i, j] * x[i][j]
                           for i in range(n_uav) for j in range(n_parts)) + 0.3 * max_load

        prob.solve(pulp.PULP_CBC_CMD(msg=False))

        if pulp.LpStatus[prob.status] != "Optimal":
            continue

        # 取解
        perm = [-1] * n_uav
        for i in range(n_uav):
            for j in range(n_parts):
                if x[i][j].varValue is not None and x[i][j].varValue > 0.5:
                    perm[i] = j
                    break
        if any(v < 0 for v in perm):
            continue
        perm = tuple(perm)
        loads = [num_vps[j] for j in perm]
        max_load_val = max(loads) if loads else 0.0
        base_cost = (sum(C[i, perm[i]] for i in range(n_uav))
                     + 0.3 * max_load_val)

        stats[perm]["count"] += 1
        stats[perm]["base_costs"].append(base_cost)
        stats[perm]["max_loads"].append(max_load_val)

    if not stats:
        # 理论上不会发生，兜底用 deterministic C
        best_perm = None
        best_cost = float("inf")
        for perm in itertools.permutations(range(n_parts)):
            total = 0.0
            loads = []
            for i in range(n_uav):
                j = perm[i]
                total += C[i, j]
                loads.append(num_vps[j])
            max_load = max(loads) if loads else 0.0
            base_cost = total + 0.3 * max_load
            if base_cost < best_cost:
                best_cost = base_cost
                best_perm = perm
        allocation = {i: IDX_TO_PART[j] for i, j in enumerate(best_perm)}
        max_load = max(num_vps[list(best_perm)]) if best_perm is not None else 0.0
        return allocation, max_load

    # 选众数 + 期望成本最低的方案
    best_perm = None
    best_count = -1
    best_mean_cost = float("inf")
    best_max_load = 0.0
    for perm, info in stats.items():
        count = info["count"]
        mean_cost = float(np.mean(info["base_costs"]))
        mean_max_load = float(np.mean(info["max_loads"]))
        if count > best_count or (count == best_count and mean_cost < best_mean_cost):
            best_perm = perm
            best_count = count
            best_mean_cost = mean_cost
            best_max_load = mean_max_load

    allocation = {i: IDX_TO_PART[best_perm[i]] for i in range(len(best_perm))}
    return allocation, best_max_load

# ============================== SA-CTA: 协同 VNS 微调 ==============================

def compute_allocation_cost(allocation_list, part_info, interference_penalty, sym_error):
    """
    计算给定分配方案的全局协同 cost（用于 SA-CTA 的 VNS）：
    - total_path_length（起点到质心 + 简单路径估计）
    - interference_penalty（与分配无关，这里当常数）
    - time_sync：基于路径长度估计的最大飞行时间差（>10s 才记惩罚）
    - sym_error：左右翼对称误差（>阈值才记惩罚）
    """
    n_uav = len(allocation_list)
    per_uav_path = []
    for i, part in enumerate(allocation_list):
        info = part_info[part]
        centroid = info["centroid"]
        start = UAV_STARTS[i]
        start_dist = np.linalg.norm(start - centroid)
        leg_len = info["path_length_est"] + start_dist
        per_uav_path.append(leg_len)

    total_path_length = float(np.sum(per_uav_path))
    times = [l / UAV_SPEED for l in per_uav_path] if per_uav_path else [0.0]
    max_time_diff = float(max(times) - min(times)) if len(times) > 1 else 0.0
    time_sync_penalty = max(0.0, max_time_diff - 10.0)

    sym_penalty = max(0.0, sym_error - SYM_THRESHOLD)

    total_cost = total_path_length + interference_penalty + time_sync_penalty + sym_penalty

    metrics = {
        "total_path_length": total_path_length,
        "per_uav_path": per_uav_path,
        "time_sync_penalty": time_sync_penalty,
        "max_time_diff": max_time_diff,
        "sym_error": sym_error,
        "sym_penalty": sym_penalty,
        "interference_penalty": interference_penalty,
    }
    return total_cost, metrics

def collaborative_vns(initial_allocation, part_info, interference_penalty, sym_error,
                      max_iters=100):
    """
    在 4! 的小分配空间上做一个很轻量的 VNS：
    - 邻域：swap 两个 UAV 的任务
    - 接受更优解，当单次改进 <1% 时提前停止
    """
    current = list(initial_allocation)
    best = current[:]
    best_cost, best_metrics = compute_allocation_cost(
        best, part_info, interference_penalty, sym_error
    )
    no_improve_iters = 0

    for _ in range(max_iters):
        # Shake: 随机交换两个 UAV 的任务
        i, j = np.random.choice(len(best), size=2, replace=False)
        neighbor = best[:]
        neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
        neighbor_cost, neighbor_metrics = compute_allocation_cost(
            neighbor, part_info, interference_penalty, sym_error
        )

        if neighbor_cost + 1e-6 < best_cost:
            improvement_ratio = (best_cost - neighbor_cost) / max(best_cost, 1e-6)
            best = neighbor
            best_cost = neighbor_cost
            best_metrics = neighbor_metrics
            no_improve_iters = 0
            if improvement_ratio < 0.01:
                break
        else:
            no_improve_iters += 1
            if no_improve_iters >= 20:
                break

    return best, best_cost, best_metrics

# ============================== SA-CTA 主接口 ==============================

def sa_cta(viewpoints_dict):
    """
    Symmetry-Aware Collaborative Task Allocation (SA-CTA)
    输入：各部件视点
    输出：allocation dict，如 {0: 'body', 1: 'left_wing', 2:'right_wing', 3:'tail'}
    同时打印协同 cost / 负载均衡 / 对称误差 / 干扰指标。
    """
    print("\n=== SA-CTA: 对称感知协同任务分配（4 UAV / 4 部件） ===")

    # 1) 任务簇建模
    part_info = compute_part_clusters(viewpoints_dict)

    # 2) 代价矩阵 C[i,j]
    n_uav = len(UAV_STARTS)
    n_parts = len(PARTS)
    C = np.zeros((n_uav, n_parts), dtype=float)
    for i in range(n_uav):
        start = UAV_STARTS[i]
        for j, part in enumerate(PARTS):
            info = part_info[part]
            centroid = info["centroid"]
            num_vp = info["num_viewpoints"]
            energy = info["energy_est"]
            dist_start = np.linalg.norm(start - centroid)
            C[i, j] = num_vp * dist_start + 0.5 * energy

    # 3) 对称误差 / 干扰指标（用于 VNS cost 和报告）
    left_pts = viewpoints_dict.get("left_wing", np.zeros((0, 3)))
    right_pts = viewpoints_dict.get("right_wing", np.zeros((0, 3)))
    sym_err = compute_symmetry_error(left_pts, right_pts)
    interference_penalty, min_neighbor_dist = compute_interference_penalty(part_info)

    # 4) MILP + Monte Carlo 鲁棒分配
    allocation_milp, max_load_milp = solve_sa_cta_milp(C, part_info, sigma=0.1, num_runs=10)
    allocation_list = [allocation_milp[i] for i in range(n_uav)]

    # 5) 协同 VNS 微调
    best_alloc_list, best_cost, best_metrics = collaborative_vns(
        allocation_list, part_info, interference_penalty, sym_err
    )

    allocation_final = {i: best_alloc_list[i] for i in range(n_uav)}

    # 6) 负载均衡 & 打印指标
    loads = [part_info[allocation_final[i]]["num_viewpoints"] for i in range(n_uav)]
    load_balance = max(loads) - min(loads) if loads else 0

    print("SA-CTA 分配结果（UAV_id → part）:")
    for i in range(n_uav):
        print(f"  UAV {i}: {allocation_final[i]} "
              f"(#viewpoints={part_info[allocation_final[i]]['num_viewpoints']})")

    print("\n协同指标:")
    print(f"  total_cost (VNS): {best_cost:.3f}")
    print(f"  total_path_length_est: {best_metrics['total_path_length']:.3f}")
    print(f"  per_uav_path_est: {[f'{v:.2f}' for v in best_metrics['per_uav_path']]}")
    print(f"  load_balance (#viewpoints差): {load_balance}")
    print(f"  time_sync_penalty: {best_metrics['time_sync_penalty']:.3f} "
          f"(max_time_diff={best_metrics['max_time_diff']:.2f} s)")
    print(f"  symmetry_error: {best_metrics['sym_error']:.4f} m "
          f"(penalty={best_metrics['sym_penalty']:.4f})")
    print(f"  interference_penalty: {best_metrics['interference_penalty']:.4f} "
          f"(min_neighbor_dist={min_neighbor_dist:.3f} m)")

    return allocation_final

# ============================== 主流程：数据加载 & G²-VNS ==============================

def load_data():
    """
    从 data/processed/optimized_viewpoints.npz 读取视点；
    若文件不存在，则生成一份随机飞机模型 Demo 数据，保证脚本可直接运行。
    """
    npz_path = Path("data/processed/optimized_viewpoints.npz")
    if not npz_path.exists():
        print("[提示] 未找到 optimized_viewpoints.npz，将生成一份随机示例数据。")
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        data_to_save = {}

        # 粗略模拟一个飞机结构
        for part in PARTS:
            if part == "body":
                n = 120
                pts = np.zeros((n, 3))
                pts[:, 0] = rng.uniform(-2.0, 2.0, size=n)  # 机身沿 x
                pts[:, 1] = rng.normal(0.0, 0.2, size=n)
                pts[:, 2] = rng.normal(0.0, 0.3, size=n)
            elif part == "left_wing":
                n = 60
                pts = np.zeros((n, 3))
                pts[:, 0] = rng.uniform(-1.0, 1.0, size=n)
                pts[:, 1] = rng.uniform(2.0, 4.0, size=n)
                pts[:, 2] = rng.normal(0.0, 0.1, size=n)
            elif part == "right_wing":
                n = 60
                pts = np.zeros((n, 3))
                pts[:, 0] = rng.uniform(-1.0, 1.0, size=n)
                pts[:, 1] = rng.uniform(-4.0, -2.0, size=n)
                pts[:, 2] = rng.normal(0.0, 0.1, size=n)
            elif part == "tail":
                n = 40
                pts = np.zeros((n, 3))
                pts[:, 0] = rng.uniform(-3.5, -2.5, size=n)
                pts[:, 1] = rng.normal(0.0, 0.3, size=n)
                pts[:, 2] = rng.uniform(0.5, 1.5, size=n)
            else:
                n = 50
                pts = rng.normal(0.0, 1.0, size=(n, 3))

            data_to_save[f"{part}_viewpoints"] = pts.astype(np.float32)
            data_to_save[f"{part}_directions"] = np.tile(
                np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (pts.shape[0], 1)
            )

        np.savez_compressed(npz_path, **data_to_save)
        print(f"[提示] 已生成随机示例数据: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)
    vp, dir_dict = {}, {}
    for k in data.files:
        if k.endswith("_viewpoints"):
            part = k.replace("_viewpoints", "")
            vp[part] = data[k]
            dkey = k.replace("viewpoints", "directions")
            if dkey in data:
                dir_dict[part] = data[dkey]
            else:
                dir_dict[part] = np.tile([1, 0, 0], (len(data[k]), 1))
    return vp, dir_dict

def main():
    start_time = time.time()
    print("=== G²-VNS 多无人机路径规划 + SA-CTA ===")

    viewpoints, directions = load_data()

    # SA-CTA 多无人机任务分配（对称感知 + 协同优化）
    allocation = sa_cta(viewpoints)

    # 建立左右翼对称映射（G²-VNS 用）
    sym_map = {}
    if "left_wing" in viewpoints and "right_wing" in viewpoints:
        sym_map = build_symmetry_map(viewpoints["left_wing"], viewpoints["right_wing"])

    results = {}
    total_g2vns = 0.0

    # 找出哪个 UAV 负责 left_wing，方便在右翼上做镜像序列
    left_uav_id = None
    for uid, part in allocation.items():
        if part == "left_wing":
            left_uav_id = uid
            break

    # G²-VNS 排序 + B 样条 / minimum-snap 生成
    for uav_id, part in allocation.items():
        if part not in viewpoints:
            continue
        pts = viewpoints[part]
        dirs = directions[part]
        print(f"\nUAV {uav_id} → {part} ({len(pts)} 视点)")

        left_order = None
        if part == "right_wing" and left_uav_id is not None and left_uav_id in results:
            left_order = results[left_uav_id]["g2vns_order"]

        order, length = g2_vns_sequencing(
            pts, dirs, part,
            symmetry_map=(sym_map if part == "right_wing" else None),
            left_order=left_order
        )
        g2_path = pts[order]
        g2_dirs = dirs[order]
        bspline = create_bspline_path(g2_path)
        minsnap = minimum_snap_trajectory(g2_path)

        results[uav_id] = {
            "part": part,
            "g2vns_path": g2_path,
            "g2vns_dirs": g2_dirs,
            "g2vns_length": length,
            "g2vns_order": order,
            "bspline": bspline,
            "minsnap": minsnap,
        }
        total_g2vns += length
        print(f"  G²-VNS 序列代价: {length:.2f} (近似 m)")

    # ================== 保存供程序4和数据集构建使用 ==================
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    save_dict = {}

    for uid, r in results.items():
        part = r["part"]
        g2_path = r["g2vns_path"]
        g2_dirs = r["g2vns_dirs"]
        minsnap = r["minsnap"]

        # 旧格式：兼容你原来的 3D 可视化脚本
        save_dict[f"uav_{uid}_path"] = g2_path
        save_dict[f"uav_{uid}_directions"] = g2_dirs
        save_dict[f"uav_{uid}_part"] = part

        # 新格式：供 程序4 + build_diffusion_dataset 使用
        minsnap_dirs = compute_directions_from_path(minsnap)
        stats = compute_path_statistics_basic(minsnap)

        save_dict[f"uav_{uid}"] = {
            "part": part,
            "path": minsnap,           # ★ 看到的是 minimum-snap 曲线
            "directions": minsnap_dirs,
            "path_length": stats["total_distance"],
            "total_distance": stats["total_distance"],
            "energy_estimate": stats["energy_estimate"],
            "turn_count": stats["turn_count"],
        }

    np.savez_compressed("data/processed/allocated_paths.npz", **save_dict)

    # 可视化（完整顶刊风格）
    create_visualization(results, viewpoints)

    print(f"\n第一阶段完成！G²-VNS 总序列代价: {total_g2vns:.2f} (近似 m)")
    print(f"总耗时: {time.time()-start_time:.1f}s")
    print("allocated_paths.npz 已保存（包含 minimum-snap 曲线），可直接运行程序4")

# ============================== 完整顶刊级可视化 ==============================

def create_visualization(results, all_viewpoints, language='zh'):
    fig = plt.figure(figsize=(20, 12))
    plt.rcParams['font.size'] = 12

    titles = {
        'zh': ['G²-VNS 路径 (几何+对称优化)', 'B样条轨迹 (s=0.05)',
               'Minimum-snap 轨迹', 'G²-VNS 序列代价对比'],
        'en': ['G²-VNS Path (Geometry+Symmetry)', 'B-Spline (s=0.05)',
               'Minimum-snap Trajectory', 'G²-VNS Sequencing Cost']
    }
    labels = {
        'zh': ['机身', '左翼', '右翼', '尾翼'],
        'en': ['Body', 'Left Wing', 'Right Wing', 'Tail']
    }
    colors = {"body": "blue", "left_wing": "red", "right_wing": "green", "tail": "orange"}

    ax1 = fig.add_subplot(221, projection='3d')
    ax2 = fig.add_subplot(222, projection='3d')
    ax3 = fig.add_subplot(223, projection='3d')
    ax4 = fig.add_subplot(224)

    lengths = []
    parts_for_bar = []
    for uid, r in results.items():
        color = colors[r["part"]]
        idx = PARTS.index(r["part"])
        label = labels[language][idx]

        # G²-VNS 路径
        p = r["g2vns_path"]
        ax1.plot(p[:, 0], p[:, 1], p[:, 2], 'o-', color=color, markersize=4,
                 label=f"{label} G²-VNS")

        # B样条
        ax2.plot(r["bspline"][:, 0], r["bspline"][:, 1], r["bspline"][:, 2],
                 '-', color=color, linewidth=3, label=label)

        # Minimum-snap
        ax3.plot(r["minsnap"][:, 0], r["minsnap"][:, 1], r["minsnap"][:, 2],
                 '-', color=color, linewidth=3, label=label)

        lengths.append(r["g2vns_length"])
        parts_for_bar.append(label)

    for ax in (ax1, ax2, ax3):
        ax.legend()
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.grid(True, alpha=0.3)

    ax1.set_title(titles[language][0])
    ax2.set_title(titles[language][1])
    ax3.set_title(titles[language][2])

    # G²-VNS 序列代价柱状图
    ax4.bar(parts_for_bar, lengths,
            color=[colors[p] for p in [r["part"] for r in results.values()]],
            alpha=0.8)
    ax4.set_ylabel('G²-VNS 序列代价 (近似 m)' if language == 'zh' else 'G²-VNS Cost (approx. m)')
    ax4.set_title(titles[language][3])
    for i, v in enumerate(lengths):
        ax4.text(i, v + 1, f"{v:.1f}", ha='center', fontweight='bold')

    total = sum(lengths)
    ax4.text(0.02, 0.95, f"总序列代价: {total:.1f}",
             transform=ax4.transAxes, fontsize=14, fontweight='bold',
             bbox=dict(boxstyle="round", facecolor="wheat"))

    plt.tight_layout()
    suffix = "_zh" if language == 'zh' else "_en"
    Path("data/output").mkdir(parents=True, exist_ok=True)
    plt.savefig(f"data/output/path_planning_results{suffix}.png",
                dpi=300, bbox_inches='tight')
    plt.savefig(f"data/output/path_planning_results{suffix}.pdf",
                bbox_inches='tight')
    plt.close()
    print(f"可视化已保存: path_planning_results{suffix}.png/pdf")


if __name__ == "__main__":
    main()
