#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
程序1：飞机部件加载、处理与可视化
功能：
1. 从GLB文件中加载已命名的飞机部件。
2. 使用标准坐标系变换，将模型从Y-up矫正为Z-up，解决“翻身”问题。
3. 为每个部件生成合理密度的点云代理。
4. 生成SCI期刊风格的专业分析图，并保存数据。

输入：plane.glb (包含body, left_wing, right_wing, tail四个命名部分)
输出：
- data/processed/parts_point_clouds.npz (用于后续程序的点云数据)
- data/output/combined_colored_pc.pcd (用于快速预览的彩色点云)
- data/output/airplane_analysis_en.png/pdf (英文版专业分析图)
- data/output/airplane_analysis_zh.png/pdf (中文版专业分析图)
"""

import numpy as np
import trimesh
import open3d as o3d
import os
import warnings
from pathlib import Path

# 忽略trimesh和numpy的一些常见警告
warnings.filterwarnings('ignore', category=UserWarning)

def setup_directories():
    """创建项目所需的目录结构"""
    Path("data/input_models").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/output").mkdir(parents=True, exist_ok=True)
    print("✓ 目录结构已设置。")

def extract_named_meshes(scene, part_names):
    """
    从trimesh场景中提取指定名称的网格，并智能合并。
    (最终兼容版，处理不同版本的trimesh返回结构)
    """
    print("\n[步骤 2/7] 提取并合并部件...")
    extracted_meshes = {}
    part_geometries = {part: [] for part in part_names}
    
    # scene.graph.nodes 是一个更可靠的属性，返回所有节点的名称
    all_nodes = scene.graph.nodes

    for node_name in all_nodes:
        # scene.graph[node_name] 返回一个元组 (transform, geometry_name)
        # 我们需要检查这个元组是否存在且长度正确
        node_data = scene.graph.get(node_name)
        if not node_data or len(node_data) < 2:
            continue # 跳过没有变换或几何信息的节点

        transform, geom_name = node_data[0], node_data[1]

        # 检查节点是否关联了有效的几何体
        if geom_name and geom_name in scene.geometry:
            # 复制几何体以避免修改原始场景
            geom = scene.geometry[geom_name].copy()
            # 应用变换，将几何体转换到世界坐标系
            geom.apply_transform(transform)

            for part_name in part_names:
                # 检查节点名称是否包含部件关键字
                if part_name.lower() in node_name.lower():
                    part_geometries[part_name].append(geom)
                    print(f"  分配: 节点'{node_name}' -> 部件'{part_name}'")
                    break # 分配给第一个匹配的部件后就停止
    
    # --- 后续的合并逻辑保持不变 ---
    for part_name, geometries in part_geometries.items():
        if not geometries:
            print(f"  警告: 未找到部件 '{part_name}' 的任何几何体。")
            continue
        
        if len(geometries) == 1:
            extracted_meshes[part_name] = geometries[0]
        else:
            try:
                combined_mesh = trimesh.util.concatenate(geometries)
                extracted_meshes[part_name] = combined_mesh
                print(f"  合并: {len(geometries)}个几何体已合并为 '{part_name}'")
            except Exception as e:
                print(f"  错误: 合并 '{part_name}' 的几何体失败: {e}。将使用最大的一个。")
                largest_geom = max(geometries, key=lambda x: len(x.vertices))
                extracted_meshes[part_name] = largest_geom

    if not extracted_meshes:
        raise ValueError("未能从GLB文件中提取任何指定的部件。请检查GLB中的节点命名。")

    print(f"✓ 成功提取 {len(extracted_meshes)} 个部件。")
    return extracted_meshes

def correct_airplane_orientation(mesh_dict):
    """
    使用标准的坐标系转换，将从GLB加载的Y-up模型转换为Z-up。
    """
    print("\n[步骤 3/7] 矫正飞机姿态 (Y-up -> Z-up)...")
    
    # 标准的从 Y-up 到 Z-up 变换: 绕X轴旋转90度
    y_to_z_up_transform = trimesh.transformations.rotation_matrix(
        angle=np.pi / 2, direction=[1, 0, 0]
    )

    corrected_mesh_dict = {}
    for part_name, mesh in mesh_dict.items():
        # 复制以避免修改原始字典
        corrected_mesh = mesh.copy()
        corrected_mesh.apply_transform(y_to_z_up_transform)
        corrected_mesh_dict[part_name] = corrected_mesh
    
    print("  ✓ 所有部件已转换为 Z-up 坐标系。")
    return corrected_mesh_dict

def smart_mesh_sampling(mesh, target_points=5000):
    """
    Args:
        mesh: trimesh.Trimesh对象
        target_points: 目标点数
    
    Returns:
        points: 采样点坐标 (N, 3)
        normals: 对应的法线向量 (N, 3)
    """
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        print("    警告: 无效网格或没有面，使用顶点作为点云。")
        # 如果顶点数过多，进行随机下采样
        if len(mesh.vertices) > target_points:
            indices = np.random.choice(len(mesh.vertices), target_points, replace=False)
            vertices = mesh.vertices[indices]
        else:
            vertices = mesh.vertices
        # 如果没有面，法线信息不可靠，返回顶点和其自身的法线（如果存在）
        return vertices, mesh.vertex_normals[indices] if 'indices' in locals() else mesh.vertex_normals

    print(f"    目标采样: {target_points} 个点。")
    
    try:
        # 策略1: 表面随机采样 (80%的点)
        surface_points_count = int(target_points * 0.8)
        points1 = mesh.sample(surface_points_count)
        
        # 为这些采样点找到最近的面并获取法线
        _, _, face_indices1 = mesh.nearest.on_surface(points1)
        normals1 = mesh.face_normals[face_indices1]
        
        # 策略2: 顶点采样 (20%的点)
        vertex_points_count = target_points - surface_points_count
        if len(mesh.vertices) > vertex_points_count:
            vertex_indices = np.random.choice(len(mesh.vertices), vertex_points_count, replace=False)
        else:
            vertex_indices = np.arange(len(mesh.vertices))
        
        points2 = mesh.vertices[vertex_indices]
        # 直接使用顶点的法线
        normals2 = mesh.vertex_normals[vertex_indices]
        
        # 合并采样结果
        all_points = np.vstack([points1, points2])
        all_normals = np.vstack([normals1, normals2])
        
        print(f"    成功进行混合采样: {len(all_points)} 个点。")
        return all_points, all_normals
        
    except Exception as e:
        print(f"    混合采样失败: {e}。切换到最终备用策略。")
        # 最终备用策略：直接使用顶点
        if len(mesh.vertices) > target_points:
            indices = np.random.choice(len(mesh.vertices), target_points, replace=False)
            vertices = mesh.vertices[indices]
            vert_normals = mesh.vertex_normals[indices]
        else:
            vertices = mesh.vertices
            vert_normals = mesh.vertex_normals
        
        print(f"    最终备用: 使用 {len(vertices)} 个顶点。")
        return vertices, vert_normals

def get_sci_colors():
    """
    返回SCI顶级期刊常用的专业配色方案
    基于Nature、Science等期刊的配色标准
    """
    # 方案1：Nature风格 - 深沉稳重
    nature_colors = {
        "body": [0.2, 0.4, 0.7],      # 深蓝色（机身）
        "left_wing": [0.8, 0.2, 0.3], # 深红色（左翼）
        "right_wing": [0.3, 0.7, 0.4], # 深绿色（右翼）
        "tail": [0.9, 0.6, 0.2]       # 橙色（尾翼）
    }

    # 方案2：Science风格 - 现代简约 
    science_colors = {
        "body": [0.15, 0.3, 0.6],     # 科学蓝（机身）
        "left_wing": [0.7, 0.15, 0.2], # 科学红（左翼）
        "right_wing": [0.2, 0.6, 0.3], # 科学绿（右翼）
        "tail": [0.8, 0.5, 0.1]       # 科学橙（尾翼）
    }

    # 方案3：Cell风格 - 高对比度
    cell_colors = {
        "body": [0.1, 0.2, 0.5],      # 深海蓝（机身）
        "left_wing": [0.6, 0.1, 0.15], # 酒红色（左翼）
        "right_wing": [0.15, 0.5, 0.2], # 森林绿（右翼）
        "tail": [0.7, 0.4, 0.05]      # 琥珀色（尾翼）
    }

    return science_colors

    
def create_airplane_visualization(parts_data, part_colors, extracted_meshes, language='en'):
    """
    创建专业的飞机点云可视化（恢复为您最初的SCI期刊风格版本）
    支持中英文双语版本
    
    Args:
        parts_data: 点云数据字典
        part_colors: 部件颜色字典
        extracted_meshes: 提取的网格字典
        language: 'en' for English, 'zh' for Chinese
    """
    print(f"\n[步骤 7/7] 创建并保存专业分析图 ({'中文' if language == 'zh' else 'English'})...")
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        
        # 语言设置
        if language == 'zh':
            # 中文设置
            import matplotlib as mpl
            from matplotlib.font_manager import FontProperties
            import os
            
            try:
                # 检查常见中文字体文件是否存在
                font_paths = [r'C:\Windows\Fonts\SimHei.ttf', r'C:\Windows\Fonts\simhei.ttf', r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simsun.ttc']
                font_file = None
                for path in font_paths:
                    if os.path.exists(path):
                        font_file = path
                        print(f"  找到中文字体文件: {path}")
                        break
                
                if font_file:
                    chinese_font = FontProperties(fname=font_file)
                else:
                    chinese_font = FontProperties(family='SimHei')
                    print("  未找到字体文件，使用系统字体名称")
                
                plt.rcParams['font.sans-serif'] = ['SimHei']
                plt.rcParams['axes.unicode_minus'] = False
                print("  中文字体配置完成")
            except Exception as e:
                print(f"  中文字体设置异常: {e}")
                chinese_font = FontProperties(family='SimHei')
                plt.rcParams['font.sans-serif'] = ['SimHei']
                plt.rcParams['axes.unicode_minus'] = False
            
            titles = {'main': '飞机点云分析', 'complete': '完整飞机点云', 'side': '侧视图', 'top': '俯视图', 'stats': '各部件点云密度'}
            labels = {'points': '点数', 'components': '飞机部件', 'body': '机身', 'left_wing': '左翼', 'right_wing': '右翼', 'tail': '尾翼'}
        else:
            # 英文设置
            plt.rcParams['font.family'] = 'Arial'
            titles = {'main': 'Aircraft Point Cloud Analysis', 'complete': 'Complete Aircraft Point Cloud', 'side': 'Side View', 'top': 'Top View ', 'stats': 'Point Cloud Density by Component'}
            labels = {'points': 'Number of Points', 'components': 'Aircraft Components', 'body': 'Body', 'left_wing': 'Left Wing', 'right_wing': 'Right Wing', 'tail': 'Tail'}
        
        # 设置专业的绘图风格
        plt.style.use('default')
        plt.rcParams.update({
            'font.size': 12, 'axes.linewidth': 1.2, 'axes.labelsize': 10, 'axes.titlesize': 12, 
            'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 9, 'figure.dpi': 150,
            'savefig.dpi': 300, 'axes.grid': True, 'grid.alpha': 0.3, 'axes.axisbelow': True
        })
        
        # 创建图形
        fig = plt.figure(figsize=(16, 12), facecolor='white')
        if language == 'zh':
            fig.suptitle(titles['main'], fontsize=14, fontweight='bold', y=0.95, fontproperties=chinese_font)
        else:
            fig.suptitle(titles['main'], fontsize=14, fontweight='bold', y=0.95)
        
        # 主视图（等轴3D视图）
        ax1 = fig.add_subplot(221, projection='3d')
        if language == 'zh':
            ax1.set_title(titles['complete'], fontsize=12, pad=20, fontproperties=chinese_font)
        else:
            ax1.set_title(titles['complete'], fontsize=12, pad=20)
        
        all_points_for_bounds = []
        legend_elements = []
        
        # 绘制各部件
        for part_name in extracted_meshes.keys():
            if f"{part_name}_points" in parts_data:
                points = parts_data[f"{part_name}_points"]
                color = part_colors[part_name]
                max_display = 3000
                display_points = points[::max(1, len(points)//max_display)]
                ax1.scatter(display_points[:, 0], display_points[:, 1], display_points[:, 2], c=[color], s=2, alpha=0.8, edgecolors='none')
                legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, markersize=8, label=labels[part_name]))
                all_points_for_bounds.append(points)
        
        # 侧视图
        ax2 = fig.add_subplot(222, projection='3d')
        if language == 'zh':
            ax2.set_title(titles['side'], fontsize=12, pad=20, fontproperties=chinese_font)
        else:
            ax2.set_title(titles['side'], fontsize=12, pad=20)
        
        for part_name in extracted_meshes.keys():
            if f"{part_name}_points" in parts_data:
                points = parts_data[f"{part_name}_points"]
                color = part_colors[part_name]
                display_points = points[::max(1, len(points)//2000)]
                ax2.scatter(display_points[:, 0], display_points[:, 1], display_points[:, 2], c=[color], s=2, alpha=0.8, edgecolors='none')
        ax2.view_init(elev=0, azim=0)
        
        # 俯视图
        ax3 = fig.add_subplot(223, projection='3d')
        if language == 'zh':
            ax3.set_title(titles['top'], fontsize=12, pad=20, fontproperties=chinese_font)
        else:
            ax3.set_title(titles['top'], fontsize=12, pad=20)
        
        for part_name in extracted_meshes.keys():
            if f"{part_name}_points" in parts_data:
                points = parts_data[f"{part_name}_points"]
                color = part_colors[part_name]
                display_points = points[::max(1, len(points)//2000)]
                ax3.scatter(display_points[:, 0], display_points[:, 1], display_points[:, 2], c=[color], s=2, alpha=0.8, edgecolors='none')
        ax3.view_init(elev=90, azim=0)
        
        # 统计图
        ax4 = fig.add_subplot(224)
        part_names_display = [labels[name] for name in extracted_meshes.keys() if f"{name}_points" in parts_data]
        point_counts = [len(parts_data[f"{name}_points"]) for name in extracted_meshes.keys() if f"{name}_points" in parts_data]
        colors_for_bar = [part_colors[name] for name in extracted_meshes.keys() if f"{name}_points" in parts_data]
        
        if part_names_display:
            bars = ax4.bar(part_names_display, point_counts, color=colors_for_bar, alpha=0.8, edgecolor='white', linewidth=1.5)
            if language == 'zh':
                ax4.set_title(titles['stats'], fontsize=12, fontproperties=chinese_font)
                ax4.set_ylabel(labels['points'], fontsize=10, fontproperties=chinese_font)
                ax4.set_xlabel(labels['components'], fontsize=10, fontproperties=chinese_font)
                if part_names_display:
                    ax4.set_xticklabels(part_names_display, fontproperties=chinese_font)
            else:
                ax4.set_title(titles['stats'], fontsize=12)
                ax4.set_ylabel(labels['points'], fontsize=10)
                ax4.set_xlabel(labels['components'], fontsize=10)
            
            for bar, count in zip(bars, point_counts):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + max(point_counts)*0.01, f'{count:,}', ha='center', va='bottom', fontsize=8, fontweight='bold')
            
            ax4.spines['top'].set_visible(False)
            ax4.spines['right'].set_visible(False)
            ax4.grid(True, axis='y', alpha=0.3)
            ax4.set_axisbelow(True)
            ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))
        
        # 设置3D图的坐标范围和样式
        if all_points_for_bounds:
            all_coords = np.vstack(all_points_for_bounds)
            x_min, x_max = all_coords[:, 0].min(), all_coords[:, 0].max()
            y_min, y_max = all_coords[:, 1].min(), all_coords[:, 1].max()
            z_min, z_max = all_coords[:, 2].min(), all_coords[:, 2].max()
            
            x_center, y_center, z_center = (x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2
            max_range = max(x_max - x_min, y_max - y_min, z_max - z_min) / 2 * 1.1
            
            for i, ax in enumerate([ax1, ax2, ax3]):
                ax.set_xlim(x_center - max_range, x_center + max_range)
                ax.set_ylim(y_center - max_range, y_center + max_range)
                ax.set_zlim(z_center - max_range, z_center + max_range)
                
                if language == 'zh':
                    ax.set_xlabel('X (m)', fontsize=9, fontproperties=chinese_font)
                    ax.set_ylabel('Y (m)', fontsize=9, fontproperties=chinese_font)
                    ax.set_zlabel('Z (m)', fontsize=9, fontproperties=chinese_font)
                else:
                    ax.set_xlabel('X (m)', fontsize=9)
                    ax.set_ylabel('Y (m)', fontsize=9)
                    ax.set_zlabel('Z (m)', fontsize=9)
                
                ax.grid(True, alpha=0.3)
                ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
                ax.xaxis.pane.set_edgecolor('w'); ax.yaxis.pane.set_edgecolor('w'); ax.zaxis.pane.set_edgecolor('w')
                
                if i == 1: ax.set_xticklabels([])
                elif i == 2: ax.set_zticklabels([])
        
        ax1.view_init(elev=20, azim=45)
        if language == 'zh':
            ax1.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.05, 0.5), frameon=True, fancybox=True, shadow=True, prop=chinese_font)
        else:
            ax1.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.05, 0.5), frameon=True, fancybox=True, shadow=True)
        
        plt.tight_layout()
        
        lang_suffix = '_zh' if language == 'zh' else '_en'
        output_filename_base = Path("data/output/") / f"airplane_analysis_{lang_suffix}" 
        plt.savefig(f"{output_filename_base}.png", dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        plt.savefig(f"{output_filename_base}.pdf", bbox_inches='tight', facecolor='white', edgecolor='none')
        
        plt.close(fig)
        
        print(f"  ✓ 分析图已保存为: {output_filename_base}.png/pdf")
        
    except Exception as e:
        print(f"  错误: 创建可视化失败: {e}")
        import traceback
        traceback.print_exc()


def main():
    """主执行函数"""
    setup_directories()

    # --- 输入配置 ---
    input_file = Path("data/input_models/plane.glb")
    part_names = ["body", "left_wing", "right_wing", "tail"]
    part_target_points = {"body": 10000, "left_wing": 7000, "right_wing": 7000, "tail": 5000}
    part_colors = get_sci_colors()
    
    # --- 输出路径 ---
    output_npz = Path("data/processed/parts_point_clouds.npz")
    output_pcd = Path("data/output/combined_colored_pc.pcd")

    print("=" * 60)
    print("程序1: 飞机部件加载、处理与可视化")
    print("=" * 60)

    try:
        # 1. 加载GLB文件
        print(f"\n[步骤 1/7] 加载GLB文件: {input_file}")
        if not input_file.exists():
            raise FileNotFoundError(f"输入文件未找到: {input_file}。请将您的plane.glb文件放入data/input_models/目录。")
        scene = trimesh.load(input_file, force='scene')

        # 2. 提取并合并命名部件
        extracted_meshes = extract_named_meshes(scene, part_names)
        
        # 3. 矫正飞机姿态
        corrected_meshes = correct_airplane_orientation(extracted_meshes)

        # 4. 为每个部件生成点云
        print(f"\n[步骤 4/7] 为每个部件生成点云...")
        parts_data = {}
        total_points = 0
        for part_name, mesh in corrected_meshes.items():
            target = part_target_points.get(part_name, 5000)
            points, normals = smart_mesh_sampling(mesh, target)
            if len(points) > 0:
                parts_data[f"{part_name}_points"] = points
                parts_data[f"{part_name}_normals"] = normals
                total_points += len(points)
        print(f"✓ 总计生成 {total_points} 个点。")

        # 5. 保存Numpy数组
        print(f"\n[步骤 5/7] 保存处理后的点云数据...")
        np.savez_compressed(output_npz, **parts_data)
        print(f"  ✓ 数据已保存到: {output_npz}")
        
        # 6. 创建并保存彩色PCD文件
        print(f"\n[步骤 6/7] 创建并保存彩色PCD文件...")
        combined_points, combined_colors = [], []
        for part_name in part_colors.keys():
            if f"{part_name}_points" in parts_data:
                points = parts_data[f"{part_name}_points"]
                color_arr = np.tile(part_colors[part_name], (len(points), 1))
                combined_points.append(points)
                combined_colors.append(color_arr)
        
        if combined_points:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(np.vstack(combined_points))
            pcd.colors = o3d.utility.Vector3dVector(np.vstack(combined_colors))
            o3d.io.write_point_cloud(str(output_pcd), pcd)
            print(f"  ✓ 彩色点云已保存到: {output_pcd}")

        # 7. 创建并保存分析图
        create_airplane_visualization(parts_data, part_colors, extracted_meshes, language='en')
        create_airplane_visualization(parts_data, part_colors, extracted_meshes, language='zh')

        print("\n" + "=" * 60)
        print("全部处理完成！")
        print("=" * 60)

    except Exception as e:
        print(f"\n处理过程中发生严重错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()