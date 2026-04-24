import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from djitellopy import Tello


# 全局坐标系到 Tello 机体系的映射约定：
# 1. 规划引擎输出的 points 为世界坐标系下的绝对位置，单位为米。
# 2. 这里假设世界坐标系与起飞时 Tello 朝向对齐：
#    - 世界系 +X -> Tello 机体系前方 +x
#    - 世界系 +Y -> Tello 机体系左侧 +y
#    - 世界系 +Z -> Tello 机体系上方 +z
# 3. 因此，相邻绝对点做差后，可直接映射为 Tello go_xyz_speed 所需的局部相对位移。
# 4. 若你的真实实验场地中世界系 +Y 定义为“向右”，则应将 dy 取反后再发送。


NPZ_PATH = Path("data/processed/optimized_paths_uav_0.npz")
STEP_INTERVAL = 20
GO_SPEED_CM_S = 20
MIN_COMMAND_CM = 20
MAX_COMMAND_CM = 500
TAKEOFF_STABILIZE_SECONDS = 3


def load_points(npz_path: Path) -> np.ndarray:
    """加载 npz 文件中的 trajectory_points 绝对轨迹点，返回 Nx3 的米制数组。"""
    if not npz_path.exists():
        raise FileNotFoundError(f"轨迹文件不存在: {npz_path}")

    with np.load(npz_path) as data:
        if "trajectory_points" not in data:
            raise KeyError(f"npz 文件中不存在 'trajectory_points' 数组: {npz_path}")
        points = np.asarray(data["trajectory_points"], dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"'trajectory_points' 必须是 Nx3 数组，当前形状为: {points.shape}")
    if len(points) < 2:
        raise ValueError("轨迹点数量不足，至少需要 2 个点。")

    return points


def downsample_points(points: np.ndarray, step_interval: int) -> np.ndarray:
    """轨迹抽稀：每隔 step_interval 个点保留一个关键点，并确保终点保留。"""
    if step_interval <= 0:
        raise ValueError("step_interval 必须为正整数。")

    sampled = points[::step_interval]
    if not np.allclose(sampled[-1], points[-1]):
        sampled = np.vstack([sampled, points[-1]])
    return sampled


def meter_delta_to_tello_command(delta_m: np.ndarray) -> Tuple[int, int, int]:
    """将米制差分位移转换为 Tello `go_xyz_speed` 所需的厘米整数指令。"""
    delta_cm = np.rint(delta_m * 100.0).astype(int)
    dx, dy, dz = (int(delta_cm[0]), int(delta_cm[1]), int(delta_cm[2]))

    if dx == 0 and dy == 0 and dz == 0:
        raise ValueError("相邻关键点位移为 0，无法生成有效 go 指令。")

    max_abs = max(abs(dx), abs(dy), abs(dz))
    if max_abs > MAX_COMMAND_CM:
        raise ValueError(
            f"单条 go 指令位移超过 Tello 限制 {MAX_COMMAND_CM} cm: {(dx, dy, dz)}"
        )

    if 0 < abs(dx) < MIN_COMMAND_CM:
        dx = MIN_COMMAND_CM if dx > 0 else -MIN_COMMAND_CM
    if 0 < abs(dy) < MIN_COMMAND_CM:
        dy = MIN_COMMAND_CM if dy > 0 else -MIN_COMMAND_CM
    if 0 < abs(dz) < MIN_COMMAND_CM:
        dz = MIN_COMMAND_CM if dz > 0 else -MIN_COMMAND_CM

    return dx, dy, dz


def build_displacement_sequence(points: np.ndarray, step_interval: int) -> List[Tuple[int, int, int]]:
    """将绝对轨迹点转换为下采样后的局部差分位移序列，单位为厘米。"""
    key_points = downsample_points(points, step_interval)
    commands: List[Tuple[int, int, int]] = []

    for index in range(len(key_points) - 1):
        delta_m = key_points[index + 1] - key_points[index]
        try:
            command = meter_delta_to_tello_command(delta_m)
        except ValueError as exc:
            print(f"[跳过] 第 {index} 段关键点无法生成 go 指令: {exc}")
            continue
        commands.append(command)

    if not commands:
        raise RuntimeError("抽稀后未生成任何有效位移指令，请检查轨迹尺度或 step_interval。")

    return commands


def execute_trajectory(commands: List[Tuple[int, int, int]]) -> None:
    """连接 Tello，起飞后依次执行轨迹，并确保最终降落。"""
    tello = Tello()
    has_taken_off = False

    try:
        print("正在连接 Tello ...")
        tello.connect()
        battery = tello.get_battery()
        print(f"Tello 已连接，当前电量: {battery}%")

        input("轨迹已就绪。确认环境安全后，按回车键开始执行轨迹...")

        print("起飞中...")
        tello.takeoff()
        has_taken_off = True

        print(f"悬停稳定 {TAKEOFF_STABILIZE_SECONDS} 秒...")
        time.sleep(TAKEOFF_STABILIZE_SECONDS)

        for step_id, (dx, dy, dz) in enumerate(commands, start=1):
            print(
                f"执行第 {step_id}/{len(commands)} 条指令: "
                f"go_xyz_speed({dx}, {dy}, {dz}, {GO_SPEED_CM_S})"
            )
            tello.go_xyz_speed(dx, dy, dz, GO_SPEED_CM_S)

        print("轨迹执行完成，准备降落...")
    finally:
        if has_taken_off:
            try:
                print("执行安全降落...")
                tello.land()
            except Exception as exc:
                print(f"[WARN] 降落指令发送失败: {exc}")

        try:
            tello.end()
        except Exception:
            pass


def main() -> None:
    points = load_points(NPZ_PATH)
    print(f"已加载轨迹点数: {len(points)}")

    commands = build_displacement_sequence(points, STEP_INTERVAL)
    print(f"抽稀后关键位移指令数: {len(commands)}")

    for preview_id, (dx, dy, dz) in enumerate(commands[:5], start=1):
        print(f"预览指令 {preview_id}: dx={dx} cm, dy={dy} cm, dz={dz} cm")

    execute_trajectory(commands)


if __name__ == "__main__":
    main()

