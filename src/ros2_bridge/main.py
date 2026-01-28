import sys
import os

# 프로젝트 루트 디렉토리를 Python 경로에 추가
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import rclpy
from rclpy.executors import MultiThreadedExecutor
# 프로젝트 루트가 sys.path에 추가되었으므로 src에서 임포트 가능
from src.env.isaac_env import IsaacEnv
from src.ros2_bridge.robot_state_node import RobotStateNode
from src.ros2_bridge.command_node import CommandNode
from src.ros2_bridge.path_visualizer_node import PathVisualizer

def main():
    rclpy.init()
    # Isaac 환경 생성
    # 시각화를 위해 GUI 모드(headless=False)로 실행
    env = IsaacEnv(usd_path='path/to/robot.usd', headless=False)
    # ROS2 노드 인스턴스화 (필요한 경우 환경 전달)
    robot_state_node = RobotStateNode(env)
    command_node = CommandNode(env)
    path_visualizer_node = PathVisualizer()

    executor = MultiThreadedExecutor()
    executor.add_node(robot_state_node)
    executor.add_node(command_node)
    executor.add_node(path_visualizer_node)

    try:
        executor.spin()
    finally:
        # 정리
        env.close()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
