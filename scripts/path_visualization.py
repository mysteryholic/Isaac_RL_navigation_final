import sys
import os

# 프로젝트 루트 디렉토리를 Python 경로에 추가
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import matplotlib
matplotlib.use('Agg')  # Headless 백엔드 사용
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def visualize_episode(log_file, episode_num, output_file):
    """
    궤적 데이터가 포함된 로그 파일(CSV 형식)을 읽습니다:
    step, robot_x, robot_y, goal_x, goal_y, obstacle_x, obstacle_y
    """
    try:
        data = pd.read_csv(log_file)
    except FileNotFoundError:
        print(f"로그 파일을 찾을 수 없습니다: {log_file}")
        return

    # 로그 파일이 에피소드별로 구분되어 있다면 필터링, 그렇지 않으면 단일 에피소드 파일로 가정
    # 이 예제에서는 파일에 요청된 에피소드 데이터가 포함되어 있다고 가정
    
    plt.figure(figsize=(10, 10))
    
    # 목표 지점 플롯
    goal_x = data['goal_x'].iloc[0]
    goal_y = data['goal_y'].iloc[0]
    plt.scatter(goal_x, goal_y, c='g', marker='*', s=200, label='Goal')
    
    # 로봇 궤적 플롯
    plt.plot(data['robot_x'].to_numpy(), data['robot_y'].to_numpy(), c='b', label='Robot Path')
    plt.scatter(data['robot_x'].iloc[0], data['robot_y'].iloc[0], c='b', marker='o', label='Start')
    plt.scatter(data['robot_x'].iloc[-1], data['robot_y'].iloc[-1], c='b', marker='x', label='End')
    
    # 장애물 플롯 (이 시각화 스텁에서는 정적이라고 가정)
    # 장애물이 동적인 경우 구름이나 궤적으로 플롯할 수 있음
    if 'obstacle_x' in data.columns:
        plt.scatter(data['obstacle_x'], data['obstacle_y'], c='r', marker='s', label='Obstacle')

    plt.title(f'Episode {episode_num} Trajectory')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    
    plt.savefig(output_file)
    print(f"시각화 결과가 저장되었습니다: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_file", type=str, required=True, help="CSV 로그 파일 경로")
    parser.add_argument("--episode", type=int, default=0, help="시각화할 에피소드 번호")
    parser.add_argument("--output", type=str, default="trajectory.png", help="출력 이미지 파일")
    args = parser.parse_args()
    
    visualize_episode(args.log_file, args.episode, args.output)
