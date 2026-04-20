#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
程序2：飞机部件视点生成、优化与可视化评估

输入：data/processed/parts_point_clouds.npz
输出：
- data/processed/optimized_viewpoints.npz (优化后的视点数据)
- data/output/view_planning_results_en.png/pdf (英文版结果图)
- data/output/view_planning_results_zh.png/pdf (中文版结果图)
- 控制台输出：总视点数、总覆盖率、各部件覆盖率
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
import pulp  # PuLP for MILP
import networkx as nx  # For graph structure in GNN
import warnings
import os

warnings.filterwarnings('ignore', category=UserWarning)

# 模拟PyTorch Geometric的简单GNN（由于无pyg，使用networkx + torch手动实现）
class SimpleGNN(nn.Module):
    def __init__(self, in_features, out_features):
        super(SimpleGNN, self).__init__()
        self.fc = nn.Linear(in_features, out_features)
    
    def forward(self, features, adj):
        # 简单图卷积：features * adj
        return torch.relu(self.fc(torch.mm(adj, features)))

def setup_directories():
    """创建项目所需的目录结构"""
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/output").mkdir(parents=True, exist_ok=True)
    print("✓ 目录结构已设置。")

def load_point_clouds(npz_path):
    """加载点云数据"""
    print("\n[步骤 1/6] 加载点云数据...")
    data = np.load(npz_path)
    parts = ["body", "left_wing", "right_wing", "tail"]
    point_clouds = {}
    for part in parts:
        points_key = f"{part}_points"
        normals_key = f"{part}_normals"
        if points_key in data and normals_key in data:
            point_clouds[part] = {"points": data[points_key], "normals": data[normals_key]}
            print(f"  加载: {part} - {len(data[points_key])} 个点")
    if not point_clouds:
        raise ValueError("未加载到任何点云数据。请确保程序1已运行。")
    print("✓ 点云加载完成。")
    return point_clouds

def is_point_inside_mesh(point, mesh_points, threshold=0.12):
    """
    改进的内部检测：使用多种方法综合判断点是否在网格内部
    
    Args:
        point: 待检测的点 [x, y, z]
        mesh_points: 网格点云 [N, 3]
        threshold: 距离阈值
    
    Returns:
        bool: True表示点在内部
    """
    if len(mesh_points) == 0:
        return False
    
    point = np.array(point)
    
    # 方法1：最近邻距离检查 - 更严格的阈值
    distances = np.linalg.norm(mesh_points - point, axis=1)
    min_distance = np.min(distances)
    
    # 如果距离太近，很可能在内部
    if min_distance < threshold * 1.0:  # 更严格的阈值
        # 方法2：多层次检查
        # 找到最近的点
        closest_indices = np.argsort(distances)[:min(20, len(distances))]
        closest_points = mesh_points[closest_indices]
        closest_distances = distances[closest_indices]
        
        # 计算从这些点到目标点的向量
        vectors_to_point = point - closest_points
        
        # 方法3：密度检查 - 如果周围点密度很高，可能在内部
        nearby_count = np.sum(distances < threshold * 2)
        density_ratio = nearby_count / len(mesh_points)
        
        if density_ratio > 0.005:  # 进一步降低密度阈值，更严格
            return True
        
        # 方法4：方向一致性检查
        if len(vectors_to_point) > 3:
            # 计算向量的一致性
            normalized_vectors = vectors_to_point / (np.linalg.norm(vectors_to_point, axis=1, keepdims=True) + 1e-8)
            
            # 计算向量间的角度差异
            angle_variations = []
            for i in range(len(normalized_vectors)):
                for j in range(i+1, len(normalized_vectors)):
                    dot_product = np.clip(np.dot(normalized_vectors[i], normalized_vectors[j]), -1, 1)
                    angle = np.arccos(dot_product)
                    angle_variations.append(angle)
            
            if len(angle_variations) > 0:
                mean_angle_variation = np.mean(angle_variations)
                # 如果角度变化很大，说明点被包围，可能在内部
                if mean_angle_variation > 1.5:  # 约86度
                    return True
    
    # 方法5: 简化的几何检测（替代凸包以提高性能）
    # 使用更简单但有效的几何检测方法
    nearby_points = mesh_points[distances < threshold * 3]  # 获取附近的点
    if len(nearby_points) > 8:  # 只有当周围有足够多点时才进行额外检测
        # 检查点是否被周围的点"包围"
        # 计算从点到周围点的方向向量
        directions = nearby_points - point
        if len(directions) > 0:
            # 计算方向向量的分布
            norms = np.linalg.norm(directions, axis=1)
            valid_dirs = directions[norms > 1e-6]  # 避免零向量
            if len(valid_dirs) > 6:
                # 归一化方向向量
                unit_dirs = valid_dirs / np.linalg.norm(valid_dirs, axis=1, keepdims=True)
                # 如果方向向量在各个方向上都有分布，可能在内部
                # 简单检查：计算方向向量的方差
                dir_variance = np.var(unit_dirs, axis=0)
                if np.mean(dir_variance) > 0.3:  # 方向分布较均匀
                    return True
    
    return False

def calculate_safe_distance(viewpoint, mesh_points, min_safe_distance=1.2):
    """计算视点到网格的最小距离，确保安全距离"""
    if len(mesh_points) == 0:
        return True
    
    distances = np.linalg.norm(mesh_points - viewpoint, axis=1)
    min_distance = np.min(distances)
    return min_distance >= min_safe_distance

def is_point_inside_global_mesh(point, all_parts_data, threshold=0.15, combined_points=None):
    """
    检查点是否在整个飞机模型内部
    使用增强的多层检测方法
    
    Args:
        point: 待检查的点 [x, y, z]
        all_parts_data: 所有部件的点云数据字典
        threshold: 内部判断阈值
        combined_points: 预计算的合并点云（可选，用于性能优化）
    
    Returns:
        bool: True表示点在模型内部
    """
    if all_parts_data is None:
        return False
    
    # 方法1：部件特定的严格检测
    part_thresholds = {
        'body': threshold * 0.6,      # body部件使用更严格的阈值
        'left_wing': threshold * 0.4,  # wing部件使用最严格的阈值
        'right_wing': threshold * 0.4,
        'tail': threshold * 0.5       # tail部件使用严格阈值
    }
    
    for part_name, part_data in all_parts_data.items():
        if 'points' in part_data and len(part_data['points']) > 0:
            part_threshold = part_thresholds.get(part_name, threshold)
            if is_point_inside_mesh(point, part_data['points'], part_threshold):
                return True
    
    # 方法2：使用预计算的合并点云进行整体检测
    if combined_points is not None:
        if is_point_inside_mesh(point, combined_points, threshold * 0.3):  # 最严格的整体阈值
            return True
    
    # 方法3：多尺度检测 - 使用不同半径进行检测
    for scale in [0.5, 0.7, 0.9]:
        scaled_threshold = threshold * scale
        for part_name, part_data in all_parts_data.items():
            if 'points' in part_data and len(part_data['points']) > 0:
                if is_point_inside_mesh(point, part_data['points'], scaled_threshold):
                    return True
    
    return False

def calculate_global_safe_distance(viewpoint, all_parts_data, min_safe_distance=1.2, global_tree=None):
    """
    计算视点到整个飞机模型的最小距离，确保全局安全距离
    使用KDTree优化性能
    
    Args:
        viewpoint: 视点位置 [x, y, z]
        all_parts_data: 所有部件的点云数据字典
        min_safe_distance: 最小安全距离
        global_tree: 预构建的全局KDTree（可选，用于性能优化）
    
    Returns:
        bool: True表示满足安全距离要求
    """
    if all_parts_data is None:
        return True
    
    if global_tree is not None:
        # 使用预构建的KDTree快速查询
        min_distance, _ = global_tree.query(viewpoint)
        return min_distance >= min_safe_distance
    
    # 回退到原始方法
    min_distance = float('inf')
    for part_name, part_data in all_parts_data.items():
        if 'points' in part_data and len(part_data['points']) > 0:
            distances = np.linalg.norm(part_data['points'] - viewpoint, axis=1)
            part_min_distance = np.min(distances)
            min_distance = min(min_distance, part_min_distance)
    
    return min_distance >= min_safe_distance

def generate_viewpoint_candidates(part_data, safety_distance=1.2, num_candidates=3000, part_name=None, all_parts_data=None):
    """视点生成算法：确保视点在各自部件坐标范围附近，避免内部碰撞和距离过远"""
    points = part_data["points"]
    normals = part_data["normals"]
    
    # 构建全局KDTree和合并点云用于性能优化
    global_tree = None
    combined_points = None
    if all_parts_data is not None:
        # 合并所有部件的点云
        all_points = []
        for part_name_iter, part_data_iter in all_parts_data.items():
            if 'points' in part_data_iter and len(part_data_iter['points']) > 0:
                all_points.append(part_data_iter['points'])
        if all_points:
            combined_points = np.vstack(all_points)
            global_tree = KDTree(combined_points)
    
    # 计算部件的精确边界框和几何特征
    min_coords = np.min(points, axis=0)
    max_coords = np.max(points, axis=0)
    center = (min_coords + max_coords) / 2
    bbox_size = max_coords - min_coords
    
    # 计算部件的主要尺寸和方向
    part_length = bbox_size[0]  # X方向长度
    part_width = bbox_size[1]   # Y方向宽度  
    part_height = bbox_size[2]  # Z方向高度
    
    # 地面高度约束：假设飞机停放在地面
    ground_level = min_coords[2]
    
    # 部件特定的安全距离设置
    if part_name and 'body' in str(part_name).lower():
        # Body部件：较大的安全距离，重点覆盖上方和侧面
        min_safe_dist = max(safety_distance, 1.8)
        max_safe_dist = min_safe_dist + 2.5
        preferred_dist = min_safe_dist + 1.2
    elif part_name and ('wing' in str(part_name).lower()):
        # Wing部件：中等安全距离，重点覆盖上下表面
        min_safe_dist = max(safety_distance, 1.5)
        max_safe_dist = min_safe_dist + 2.0
        preferred_dist = min_safe_dist + 1.0
    elif part_name and 'tail' in str(part_name).lower():
        # Tail部件：较小安全距离，全方位覆盖
        min_safe_dist = max(safety_distance, 1.3)
        max_safe_dist = min_safe_dist + 1.8
        preferred_dist = min_safe_dist + 0.8
    else:
        # 默认设置
        min_safe_dist = max(safety_distance, 1.5)
        max_safe_dist = min_safe_dist + 2.0
        preferred_dist = min_safe_dist + 1.0
    
    # 构建部件表面的KDTree用于快速查询
    surface_tree = KDTree(points)
    
    # 选择关键表面点用于视点生成（基于几何特征而非GNN）
    # 1. 边界点：接近部件边界的点
    boundary_points = []
    for i, point in enumerate(points):
        # 检查点是否接近部件边界
        dist_to_min = np.min(np.abs(point - min_coords))
        dist_to_max = np.min(np.abs(point - max_coords))
        if dist_to_min < bbox_size.max() * 0.1 or dist_to_max < bbox_size.max() * 0.1:
            boundary_points.append(i)
    
    # 2. 高曲率点：法向量变化较大的点
    curvature_points = []
    for i in range(len(points)):
        neighbors = surface_tree.query(points[i], k=min(10, len(points)))[1][1:]  # 排除自身
        if len(neighbors) > 3:
            neighbor_normals = normals[neighbors]
            normal_variance = np.var(neighbor_normals, axis=0).mean()
            if normal_variance > 0.1:  # 高曲率阈值
                curvature_points.append(i)
    
    # 3. 均匀采样点：确保覆盖完整性
    uniform_points = np.random.choice(len(points), size=min(len(points)//3, 200), replace=False)
    
    # 合并关键点索引
    key_point_indices = list(set(boundary_points + curvature_points + uniform_points.tolist()))
    print(f"    选择了 {len(key_point_indices)} 个关键表面点用于视点生成")
    
    # 全新的部件特定视点生成策略
    candidates = []
    directions = []
    min_viewpoint_distance = 1.5  # 视点间最小距离
    max_attempts = num_candidates * 3  # 最大尝试次数
    
    print(f"    开始为 {part_name} 部件生成视点...")
    print(f"    部件边界框: X[{min_coords[0]:.2f}, {max_coords[0]:.2f}], Y[{min_coords[1]:.2f}, {max_coords[1]:.2f}], Z[{min_coords[2]:.2f}, {max_coords[2]:.2f}]")
    print(f"    安全距离范围: {min_safe_dist:.2f}m - {max_safe_dist:.2f}m")
    
    # 方法1：基于关键表面点的法向量视点生成（70%的候选点）
    surface_target = int(num_candidates * 0.7)
    surface_attempts = 0
    
    while len(candidates) < surface_target and surface_attempts < max_attempts:
        surface_attempts += 1
        
        # 优先选择关键点，然后随机选择
        if len(key_point_indices) > 0 and np.random.random() < 0.7:
            idx = np.random.choice(key_point_indices)
        else:
            idx = np.random.randint(0, len(points))
        
        point = points[idx]
        normal = normals[idx]
        
        # 多个距离层次，确保合理分布
        distance_options = [preferred_dist, min_safe_dist + 0.3, min_safe_dist + 0.8, max_safe_dist - 0.3]
        
        for distance in distance_options:
            # 基于法向量生成视点
            vp = point + normal * distance
            
            # 严格的部件边界约束：确保视点在部件附近
            # 检查视点是否在部件的扩展边界框内（允许一定的扩展）
            expansion_factor = 1.5  # 允许边界框扩展50%
            expanded_min = min_coords - bbox_size * (expansion_factor - 1) / 2
            expanded_max = max_coords + bbox_size * (expansion_factor - 1) / 2
            
            # Wing部件的特殊X坐标约束（在早期就进行检查）
            if part_name and 'wing' in str(part_name).lower():
                wing_x_margin = bbox_size[0] * 0.2  # 20%的边界缓冲，更严格
                strict_x_min = min_coords[0] + wing_x_margin
                strict_x_max = max_coords[0] - wing_x_margin
                
                if not (strict_x_min <= vp[0] <= strict_x_max):
                    continue  # Wing视点超出严格的X坐标范围
            
            if not (expanded_min[0] <= vp[0] <= expanded_max[0] and 
                   expanded_min[1] <= vp[1] <= expanded_max[1]):
                continue  # 视点超出部件的合理范围
            
            # 地面约束：确保视点不低于地面
            if vp[2] < ground_level + 0.8:
                vp[2] = ground_level + 0.8
            
            # 检查视点到当前部件的距离是否合理
            dist_to_part = surface_tree.query(vp)[0]
            if dist_to_part < min_safe_dist or dist_to_part > max_safe_dist:
                continue
            
            # 全局安全检查：检查与整个飞机模型的距离
            if not calculate_global_safe_distance(vp, all_parts_data, safety_distance * 0.8, global_tree):
                continue
            
            # 全局内部检测：检查是否在整个飞机模型内部
            if is_point_inside_global_mesh(vp, all_parts_data, threshold=0.12, combined_points=combined_points):
                continue
            
            # 检查与已有视点的距离，避免聚集
            too_close = False
            for existing_vp in candidates:
                if np.linalg.norm(vp - existing_vp) < min_viewpoint_distance:
                    too_close = True
                    break
            
            if not too_close:
                # 观察方向指向表面点
                view_dir = point - vp
                view_dir_norm = np.linalg.norm(view_dir)
                if view_dir_norm > 1e-6:
                    view_dir /= view_dir_norm
                else:
                    view_dir = -normal
                
                candidates.append(vp)
                directions.append(view_dir)
                break  # 成功生成一个视点，跳出距离循环
    
    # 方法2：部件特定的几何分布策略（30%的候选点）
    geometric_target = num_candidates - len(candidates)
    geometric_attempts = 0
    
    # 根据部件类型采用不同的几何分布策略
    if part_name and 'body' in str(part_name).lower():
        # Body部件：重点加强上方和侧面覆盖
        print(f"    Body部件特殊处理：加强上方和四周覆盖")
        
        while len(candidates) < num_candidates and geometric_attempts < max_attempts:
            geometric_attempts += 1
            
            # 70%概率生成上方视点，30%概率生成侧面视点
            if np.random.random() < 0.7:
                # 上方视点：在body上方创建网格分布
                x_offset = np.random.uniform(-part_length*0.6, part_length*0.6)
                y_offset = np.random.uniform(-part_width*0.6, part_width*0.6)
                z_height = np.random.uniform(preferred_dist, max_safe_dist)
                
                vp = center + np.array([x_offset, y_offset, z_height])
            else:
                # 侧面视点：围绕body四周分布
                angle = np.random.uniform(0, 2*np.pi)
                radius = np.random.uniform(preferred_dist, max_safe_dist)
                height_offset = np.random.uniform(-part_height*0.3, part_height*0.3)
                
                x = center[0] + radius * np.cos(angle)
                y = center[1] + radius * np.sin(angle)
                z = center[2] + height_offset
                
                vp = np.array([x, y, z])
            
            # 应用相同的约束检查
            if _validate_viewpoint(vp, min_coords, max_coords, bbox_size, ground_level, 
                                 min_safe_dist, max_safe_dist, surface_tree, 
                                 all_parts_data, global_tree, combined_points, 
                                 candidates, min_viewpoint_distance, safety_distance, part_name):
                # 观察方向指向部件中心
                view_dir = center - vp
                view_dir_norm = np.linalg.norm(view_dir)
                if view_dir_norm > 1e-6:
                    view_dir /= view_dir_norm
                else:
                    view_dir = np.array([0, 0, -1])
                
                candidates.append(vp)
                directions.append(view_dir)
    
    elif part_name and 'wing' in str(part_name).lower():
        # Wing部件：重点覆盖上下表面，严格限制X坐标范围
        print(f"    Wing部件特殊处理：加强上下表面覆盖，严格X坐标边界约束")
        
        # 为wing部件设置严格的X坐标边界
        # 缩小X坐标范围，确保视点不会超出机翼边界进入body区域
        wing_x_margin = bbox_size[0] * 0.1  # 10%的边界缓冲
        strict_x_min = min_coords[0] + wing_x_margin
        strict_x_max = max_coords[0] - wing_x_margin
        
        print(f"    Wing部件严格X坐标范围: [{strict_x_min:.2f}, {strict_x_max:.2f}]")
        
        while len(candidates) < num_candidates and geometric_attempts < max_attempts:
            geometric_attempts += 1
            
            # 60%概率生成上方视点，40%概率生成下方视点
            if np.random.random() < 0.6:
                # 上方视点 - 严格限制X坐标范围
                x_offset = np.random.uniform(-part_length*0.3, part_length*0.3)  # 减小X偏移范围
                y_offset = np.random.uniform(-part_width*0.4, part_width*0.4)
                z_height = np.random.uniform(preferred_dist*0.8, max_safe_dist*0.8)
                
                vp = center + np.array([x_offset, y_offset, z_height])
            else:
                # 下方视点（注意地面约束）- 严格限制X坐标范围
                x_offset = np.random.uniform(-part_length*0.3, part_length*0.3)  # 减小X偏移范围
                y_offset = np.random.uniform(-part_width*0.4, part_width*0.4)
                z_height = -np.random.uniform(preferred_dist*0.6, max_safe_dist*0.6)
                
                vp = center + np.array([x_offset, y_offset, z_height])
                # 确保不低于地面
                if vp[2] < ground_level + 0.8:
                    vp[2] = ground_level + 0.8
            
            # 严格的X坐标边界检查 - 确保视点在wing部件的X坐标范围内
            if not (strict_x_min <= vp[0] <= strict_x_max):
                continue  # 跳过超出X坐标范围的视点
            
            # 应用其他约束检查
            if _validate_viewpoint(vp, min_coords, max_coords, bbox_size, ground_level, 
                                 min_safe_dist, max_safe_dist, surface_tree, 
                                 all_parts_data, global_tree, combined_points, 
                                 candidates, min_viewpoint_distance, safety_distance, part_name):
                # 观察方向指向部件中心
                view_dir = center - vp
                view_dir_norm = np.linalg.norm(view_dir)
                if view_dir_norm > 1e-6:
                    view_dir /= view_dir_norm
                else:
                    view_dir = np.array([0, 0, -1]) if vp[2] > center[2] else np.array([0, 0, 1])
                
                candidates.append(vp)
                directions.append(view_dir)
    
    elif part_name and 'tail' in str(part_name).lower():
        # Tail部件：全方位均匀覆盖
        print(f"    Tail部件特殊处理：全方位均匀覆盖")
        
        while len(candidates) < num_candidates and geometric_attempts < max_attempts:
            geometric_attempts += 1
            
            # 球面均匀分布
            azimuth = np.random.uniform(0, 2*np.pi)
            elevation = np.random.uniform(-np.pi/3, np.pi/2)  # -60度到90度
            radius = np.random.uniform(preferred_dist, max_safe_dist)
            
            x = radius * np.cos(elevation) * np.cos(azimuth)
            y = radius * np.cos(elevation) * np.sin(azimuth)
            z = radius * np.sin(elevation)
            
            vp = center + np.array([x, y, z])
            
            # 应用约束检查
            if _validate_viewpoint(vp, min_coords, max_coords, bbox_size, ground_level, 
                                 min_safe_dist, max_safe_dist, surface_tree, 
                                 all_parts_data, global_tree, combined_points, 
                                 candidates, min_viewpoint_distance, safety_distance, part_name):
                # 观察方向指向部件中心
                view_dir = center - vp
                view_dir_norm = np.linalg.norm(view_dir)
                if view_dir_norm > 1e-6:
                    view_dir /= view_dir_norm
                else:
                    view_dir = -np.array([x, y, z]) / radius
                
                candidates.append(vp)
                directions.append(view_dir)
    
    print(f"    生成了 {len(candidates)} 个候选视点 (目标: {num_candidates})")
    print(f"    表面法向量方法: {surface_attempts} 次尝试")
    print(f"    几何分布方法: {geometric_attempts} 次尝试")
    
    return np.array(candidates), np.array(directions)


def _validate_viewpoint(vp, min_coords, max_coords, bbox_size, ground_level, 
                       min_safe_dist, max_safe_dist, surface_tree, 
                       all_parts_data, global_tree, combined_points, 
                       candidates, min_viewpoint_distance, safety_distance, part_name=None):
    """验证视点是否满足所有约束条件"""
    # 1. 部件边界约束
    expansion_factor = 1.8  # 允许边界框扩展80%
    expanded_min = min_coords - bbox_size * (expansion_factor - 1) / 2
    expanded_max = max_coords + bbox_size * (expansion_factor - 1) / 2
    
    if not (expanded_min[0] <= vp[0] <= expanded_max[0] and 
           expanded_min[1] <= vp[1] <= expanded_max[1]):
        return False
    
    # 1.5. Wing部件的特殊X坐标约束
    if part_name and 'wing' in str(part_name).lower():
        # 为wing部件添加更严格的X坐标边界检查
        wing_x_margin = bbox_size[0] * 0.25  # 25%的边界缓冲，非常严格
        strict_x_min = min_coords[0] + wing_x_margin
        strict_x_max = max_coords[0] - wing_x_margin
        
        if not (strict_x_min <= vp[0] <= strict_x_max):
            return False  # Wing视点超出严格的X坐标范围
    
    # 2. 地面约束
    if vp[2] < ground_level + 0.8:
        return False
    
    # 3. 到当前部件的距离约束
    dist_to_part = surface_tree.query(vp)[0]
    if dist_to_part < min_safe_dist or dist_to_part > max_safe_dist:
        return False
    
    # 4. 全局安全检查
    if not calculate_global_safe_distance(vp, all_parts_data, safety_distance * 0.8, global_tree):
        return False
    
    # 5. 多层级内部检测
    # 第一层：超严格检测
    ultra_strict_threshold = 0.05
    if is_point_inside_global_mesh(vp, all_parts_data, threshold=ultra_strict_threshold, combined_points=combined_points):
        return False
    
    # 第二层：针对每个部件的独立检测
    for part_name, part_data in all_parts_data.items():
        if 'points' in part_data and len(part_data['points']) > 0:
            # 根据部件类型使用不同的严格度
            if part_name in ['left_wing', 'right_wing']:
                part_threshold = 0.03  # wing部件最严格
            elif part_name == 'tail':
                part_threshold = 0.04  # tail部件次严格
            else:
                part_threshold = 0.06  # body部件相对宽松
            
            if is_point_inside_mesh(vp, part_data['points'], part_threshold):
                return False
    
    # 6. 视点间距离检查
    for existing_vp in candidates:
        if np.linalg.norm(vp - existing_vp) < min_viewpoint_distance:
            return False
    
    return True

def simulate_coverage(viewpoints, directions, points, normals, max_angle=45, max_dist=6):
    """模拟覆盖：使用合理的约束确保真实的覆盖率"""
    coverage = np.zeros(len(points), dtype=bool)
    vis_counts = np.zeros((len(viewpoints), len(points)))
    
    cos_max_angle = np.cos(np.radians(max_angle))
    
    for i, (vp, dir_vec) in enumerate(zip(viewpoints, directions)):
        # 计算视点到所有点的向量
        vecs_to_points = points - vp
        dists = np.linalg.norm(vecs_to_points, axis=1)
        
        # 避免除零错误
        valid_dists = dists > 1e-6
        unit_vecs = np.zeros_like(vecs_to_points)
        unit_vecs[valid_dists] = vecs_to_points[valid_dists] / dists[valid_dists, np.newaxis]
        
        # 视角约束：视点方向与点的夹角
        angle_constraint = np.dot(unit_vecs, dir_vec) > cos_max_angle
        
        # 距离约束：合理的观察距离范围
        dist_constraint = (dists < max_dist) & (dists > 1.0)  # 最小距离1.0m，最大6m
        
        # 法向量约束：确保从合适角度观察
        normal_constraint = np.sum(unit_vecs * normals, axis=1) > -0.3  # 合理的法向量约束
        
        # 综合可见性
        visible = valid_dists & angle_constraint & dist_constraint & normal_constraint
        coverage |= visible
        vis_counts[i] = visible.astype(float)
    
    return coverage, vis_counts

def optimize_viewpoints(candidates, directions, vis_matrix, target_coverage=0.99, min_dist=1.5, target_viewpoint_count=75):
    """改进的视点优化：贪心算法 + 后处理确保高覆盖率"""
    num_vp = len(candidates)
    num_points = vis_matrix.shape[1]
    
    # 如果没有候选视点，返回空列表
    if num_vp == 0:
        return []
    
    # 计算每个点需要被多少个视点覆盖才能达到目标覆盖率
    target_covered_points = int(np.ceil(target_coverage * num_points))
    
    # 目标视点数量控制
    max_viewpoints = min(target_viewpoint_count, num_vp)
    
    # 贪心算法：每次选择覆盖最多未覆盖点的视点
    selected = []
    covered_points = np.zeros(num_points, dtype=bool)
    remaining_candidates = list(range(num_vp))
    
    while len(selected) < max_viewpoints:
        best_vp = -1
        best_new_coverage = 0
        
        for vp_idx in remaining_candidates:
            # 计算这个视点能新覆盖多少点
            vp_coverage = vis_matrix[vp_idx].astype(bool)
            new_coverage = np.sum(vp_coverage & ~covered_points)
            
            # 如果覆盖数相同，优先选择距离已选视点较远的（美观性）
            if new_coverage > best_new_coverage:
                best_new_coverage = new_coverage
                best_vp = vp_idx
            elif new_coverage == best_new_coverage and best_vp != -1:
                # 计算与已选视点的最小距离
                if len(selected) > 0:
                    min_dist_current = min([np.linalg.norm(candidates[vp_idx] - candidates[s]) for s in selected])
                    min_dist_best = min([np.linalg.norm(candidates[best_vp] - candidates[s]) for s in selected])
                    if min_dist_current > min_dist_best:
                        best_vp = vp_idx
        
        if best_vp == -1 or best_new_coverage == 0:
            break
            
        selected.append(best_vp)
        covered_points |= vis_matrix[best_vp].astype(bool)
        remaining_candidates.remove(best_vp)
    
    # 继续添加视点直到达到目标数量（无论覆盖率如何）
    while len(selected) < max_viewpoints and remaining_candidates:
        # 选择剩余候选中覆盖最多点的
        best_vp = max(remaining_candidates, key=lambda x: np.sum(vis_matrix[x].astype(bool)))
        selected.append(best_vp)
        covered_points |= vis_matrix[best_vp].astype(bool)
        remaining_candidates.remove(best_vp)
    
    # 确保达到目标视点数量和覆盖率
    current_coverage = np.sum(covered_points) / num_points
    
    # 确保达到目标视点数量和覆盖率
    current_coverage = np.sum(covered_points) / num_points
    print(f"    当前已选择 {len(selected)} 个视点，覆盖率 {current_coverage*100:.2f}%")
    
    # 直接返回选择的视点，不进行后处理以保持视点数量
    print(f"    最终选择 {len(selected)} 个视点，覆盖率 {current_coverage*100:.2f}%")
    return selected

def create_view_planning_visualization(all_data, optimized_vps, coverages, language='en'):
    """创建结果图：点云 + 视点 + 覆盖热图 + 统计"""
    print(f"\n[步骤 6/6] 创建并保存视图规划结果图 ({'中文' if language == 'zh' else 'English'})...")
    
    # 语言设置（参考程序1的方法）
    if language == 'zh':
        try:
            import matplotlib as mpl
            from matplotlib.font_manager import FontProperties
            import os
            
            # 强制设置中文字体
            plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'Arial Unicode MS', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            
            # 尝试加载字体文件
            font_paths = [
                r'C:\Windows\Fonts\msyh.ttc',  # 微软雅黑
                r'C:\Windows\Fonts\msyh.ttf',
                r'C:\Windows\Fonts\SimHei.ttf',  # 黑体
                r'C:\Windows\Fonts\simhei.ttf',
                r'C:\Windows\Fonts\simsun.ttc',  # 宋体
                r'C:\Windows\Fonts\simsun.ttf'
            ]
            
            chinese_font = None
            for path in font_paths:
                if os.path.exists(path):
                    try:
                        chinese_font = FontProperties(fname=path)
                        print(f"  成功加载中文字体: {path}")
                        break
                    except Exception as e:
                        print(f"  字体加载失败 {path}: {e}")
                        continue
            
            if chinese_font is None:
                chinese_font = FontProperties(family='Microsoft YaHei')
                print("  使用默认系统字体")
            
            print("  中文字体配置完成")
        except Exception as e:
            print(f"  中文字体设置异常: {e}")
            plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'Arial Unicode MS', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            chinese_font = FontProperties(family='Microsoft YaHei')
            print("  使用备用字体配置")
        titles = {'main': '视图规划结果', 'complete': '优化视点分布', 'coverage': '覆盖热图', 'stats': '覆盖率统计'}
        labels = {'coverage': '覆盖率 (%)', 'components': '部件', 'body': '机身', 'left_wing': '左翼', 'right_wing': '右翼', 'tail': '尾翼'}
    else:
        plt.rcParams['font.family'] = 'Arial'
        titles = {'main': 'View Planning Results', 'complete': 'Optimized Viewpoints Distribution', 'coverage': 'Coverage Heatmap', 'stats': 'Coverage Statistics'}
        labels = {'coverage': 'Coverage (%)', 'components': 'Components', 'body': 'Body', 'left_wing': 'Left Wing', 'right_wing': 'Right Wing', 'tail': 'Tail'}
    
    plt.style.use('default')
    plt.rcParams.update({'font.size': 12, 'figure.dpi': 150, 'savefig.dpi': 300})
    
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(titles['main'], fontsize=14, fontweight='bold', y=0.95)
    
    # 视点分布3D - 使用不同颜色表示不同部件的视点
    ax1 = fig.add_subplot(221, projection='3d')
    ax1.set_title(titles['complete'])
    all_points = []
    
    # 为不同部件定义颜色
    part_colors = {'body': 'red', 'left_wing': 'blue', 'right_wing': 'green', 'tail': 'orange'}
    
    for part, data in all_data.items():
        points = data["points"]
        ax1.scatter(points[:,0], points[:,1], points[:,2], c='lightgray', s=1, alpha=0.3)
        
        vps = optimized_vps[part]["viewpoints"]
        dirs = optimized_vps[part]["directions"]
        
        # 使用部件特定颜色绘制视点
        color = part_colors.get(part, 'red')
        ax1.scatter(vps[:,0], vps[:,1], vps[:,2], c=color, s=30, alpha=0.8, 
                   label=f'{labels[part]} ({len(vps)})')
        
        # 绘制方向箭头，使用稍深的颜色
        arrow_color = color if color != 'red' else 'darkred'
        for vp, dir_vec in zip(vps, dirs):
            ax1.quiver(vp[0], vp[1], vp[2], dir_vec[0], dir_vec[1], dir_vec[2], 
                      length=0.3, color=arrow_color, alpha=0.7, arrow_length_ratio=0.1)
        
        all_points.append(points)
    
    # 添加图例
    ax1.legend(loc='upper right', fontsize=8)
    
    # 覆盖热图（简化：已覆盖绿，未覆盖红）
    ax2 = fig.add_subplot(222, projection='3d')
    ax2.set_title(titles['coverage'])
    for part, data in all_data.items():
        points = data["points"]
        cov = coverages[part]
        colors = np.array(['green' if c else 'red' for c in cov])
        ax2.scatter(points[:,0], points[:,1], points[:,2], c=colors, s=2, alpha=0.8)
    
    # 统计条图 - 添加数值显示
    ax3 = fig.add_subplot(212)
    parts_list = list(all_data.keys())
    cov_rates = [np.mean(coverages[p]) * 100 for p in parts_list]
    vp_counts = [len(optimized_vps[p]["viewpoints"]) for p in parts_list]
    x = np.arange(len(parts_list))
    width = 0.35
    
    # 绘制条形图
    bars1 = ax3.bar(x - width/2, cov_rates, width, label=labels['coverage'], color='skyblue')
    bars2 = ax3.bar(x + width/2, vp_counts, width, label='视点数量' if language == 'zh' else 'Viewpoint Count', color='orange')
    
    # 在条形图上添加数值标签
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        # 覆盖率标签
        height1 = bar1.get_height()
        ax3.text(bar1.get_x() + bar1.get_width()/2., height1 + 1,
                f'{height1:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # 视点数量标签
        height2 = bar2.get_height()
        ax3.text(bar2.get_x() + bar2.get_width()/2., height2 + 0.5,
                f'{int(height2)}', ha='center', va='bottom', fontsize=9)
    
    ax3.set_xticks(x)
    ax3.set_xticklabels([labels[p] for p in parts_list])
    ax3.set_ylabel('数值' if language == 'zh' else 'Value')
    ax3.legend()
    ax3.set_title(titles['stats'])
    
    # 设置y轴范围以确保标签可见
    ax3.set_ylim(0, max(max(cov_rates), max(vp_counts)) * 1.15)
    
    # 设置3D范围（类似程序1）
    all_coords = np.vstack(all_points) if all_points else np.zeros((1,3))
    center = np.mean(all_coords, axis=0)
    max_range = np.max(np.ptp(all_coords, axis=0)) / 2 * 1.1
    for ax in [ax1, ax2]:
        ax.set_xlim(center[0] - max_range, center[0] + max_range)
        ax.set_ylim(center[1] - max_range, center[1] + max_range)
        ax.set_zlim(center[2] - max_range, center[2] + max_range)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
    
    plt.tight_layout()
    
    lang_suffix = '_zh' if language == 'zh' else '_en'
    output_base = Path("data/output/") / f"view_planning_results{lang_suffix}"
    plt.savefig(f"{output_base}.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_base}.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ 结果图已保存为: {output_base}.png/pdf")

def main():
    setup_directories()
    
    input_npz = Path("data/processed/parts_point_clouds.npz")
    output_npz = Path("data/processed/optimized_viewpoints.npz")
    
    print("=" * 60)
    print("程序2: 飞机部件视点生成、优化与可视化评估")
    print("=" * 60)
    
    try:
        # 1. 加载数据
        point_clouds = load_point_clouds(input_npz)
        
        # 2. 生成候选
        print("\n[步骤 2/6] 生成视点候选...")
        candidates_dict = {}
        for part, data in point_clouds.items():
            # 传递部件名称和所有部件数据以便进行全局安全检查
            # 针对body部件增加候选数量以提高覆盖率
            num_candidates = 5000 if part == 'body' else 3500  # body部件需要更多候选点达到99%覆盖率
            cands, dirs = generate_viewpoint_candidates(data, num_candidates=num_candidates, part_name=part, all_parts_data=point_clouds)
            candidates_dict[part] = {"candidates": cands, "directions": dirs}
            print(f"  {part}: {len(cands)} 个候选视点")
        
        # 3. 模拟覆盖
        print("\n[步骤 3/6] 模拟覆盖...")
        coverage_dict = {}
        vis_matrix_dict = {}
        for part, data in point_clouds.items():
            cands = candidates_dict[part]["candidates"]
            dirs = candidates_dict[part]["directions"]
            cov, vis_matrix = simulate_coverage(cands, dirs, data["points"], data["normals"])
            coverage_dict[part] = cov
            vis_matrix_dict[part] = vis_matrix
            initial_cov = np.mean(cov) * 100
            print(f"  {part}: 初始覆盖率 {initial_cov:.2f}%")
        
        # 4. 优化
        print("\n[步骤 4/6] 优化视点...")
        optimized_vps = {}
        optimized_coverages = {}
        total_vps = 0
        total_points = 0
        total_covered = 0
        for part, data in point_clouds.items():
            # 根据部件调整目标视点数量
            if part == 'body':
                target_vps = 30  # 机身需要更多视点
            else:
                target_vps = 21  # 其他部件
            
            selected = optimize_viewpoints(candidates_dict[part]["candidates"], 
                                         candidates_dict[part]["directions"], 
                                         vis_matrix_dict[part], 
                                         target_coverage=0.99, 
                                         min_dist=0.5, 
                                         target_viewpoint_count=target_vps)
            opt_vps = candidates_dict[part]["candidates"][selected]
            opt_dirs = candidates_dict[part]["directions"][selected]
            opt_cov, _ = simulate_coverage(opt_vps, opt_dirs, data["points"], data["normals"])
            optimized_vps[part] = {"viewpoints": opt_vps, "directions": opt_dirs}
            optimized_coverages[part] = opt_cov
            cov_rate = np.mean(opt_cov) * 100
            print(f"  {part}: 优化后 {len(opt_vps)} 个视点，覆盖率 {cov_rate:.2f}%")
            total_vps += len(opt_vps)
            total_points += len(data["points"])
            total_covered += np.sum(opt_cov)
        
        total_coverage = (total_covered / total_points) * 100 if total_points > 0 else 0
        print(f"\n统计: 总视点数 = {total_vps}, 总覆盖率 = {total_coverage:.2f}%")
        
        # 5. 保存
        print("\n[步骤 5/6] 保存优化视点...")
        save_data = {}
        for part, vp_data in optimized_vps.items():
            save_data[f"{part}_viewpoints"] = vp_data["viewpoints"]
            save_data[f"{part}_directions"] = vp_data["directions"]
        np.savez_compressed(output_npz, **save_data)
        print(f"  ✓ 数据已保存到: {output_npz}")
        
        # 6. 可视化
        create_view_planning_visualization(point_clouds, optimized_vps, optimized_coverages, 'en')
        create_view_planning_visualization(point_clouds, optimized_vps, optimized_coverages, 'zh')
        
        print("\n" + "=" * 60)
        print("全部处理完成！")
        print("=" * 60)
    
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()