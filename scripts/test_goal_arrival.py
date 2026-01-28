#!/usr/bin/env python3
"""
Goal Arrival Detection Test Script

목적: Isaac 환경에서 목표 지점 도착 감지가 제대로 작동하는지 테스트
- 장애물 생성 없음
- 강화학습 없음
- 단순 비례 제어로 목표까지 이동
- 도착 시 환경이 goal_reached를 올바르게 반환하는지 확인

Usage:
    py ~/rl_navigation2/scripts/test_goal_arrival.py
"""

import sys
import os
import numpy as np
import yaml

# 프로젝트 루트 경로 설정
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)

def main():
    # Config 로드
    config_path = os.path.join(project_root, 'configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 장애물 없이 환경 설정
    env_config = config['env'].copy()
    env_config['obstacles'] = {'static_count': 0, 'dynamic_count': 0}  # 장애물 없음
    
    # 환경 생성
    from src.env.isaac_env import IsaacEnv
    
    print("=" * 60)
    print("Goal Arrival Detection Test")
    print("=" * 60)
    print("[Test] 장애물 없이 환경 초기화 중...")
    
    env = IsaacEnv(
        usd_path=config['env']['usd_path'],
        headless=False,
        config=env_config
    )
    
    # 환경 리셋
    state, info = env.reset()
    
    # 테스트용 목표 설정 (로봇 근처, 쉽게 도달 가능)
    test_goal = np.array([1.0, 1.0])  # 원점에서 가까운 위치
    env._goal = test_goal
    env._update_goal_marker()
    
    print(f"[Test] 목표 위치: [{test_goal[0]:.2f}, {test_goal[1]:.2f}]")
    print(f"[Test] 로봇 시작 위치: {info.get('robot_pos', 'unknown')}")
    print("-" * 60)
    print("[Test] 목표로 이동 시작... (비례 제어)")
    
    # 간단한 비례 제어로 목표까지 이동
    max_steps = 1000
    step = 0
    goal_reached = False
    
    while step < max_steps:
        robot_pos = np.array(info.get('robot_pos', [0, 0]))
        robot_yaw = info.get('robot_yaw', 0)
        
        # 목표까지의 거리와 방향
        dx = test_goal[0] - robot_pos[0]
        dy = test_goal[1] - robot_pos[1]
        distance = np.sqrt(dx**2 + dy**2)
        target_angle = np.arctan2(dy, dx)
        
        # 각도 오차
        angle_error = target_angle - robot_yaw
        while angle_error > np.pi: angle_error -= 2 * np.pi
        while angle_error < -np.pi: angle_error += 2 * np.pi
        
        # 비례 제어
        angular_action = np.clip(3.0 * angle_error / np.pi, -1.0, 1.0)
        linear_action = max(0.5, 1.0 - abs(angle_error) / np.pi)
        
        action = np.array([linear_action, angular_action])
        
        # 환경 스텝
        state, reward, done, truncated, info = env.step(action)
        step += 1
        
        # 진행 상황 출력
        if step % 50 == 0 or step == 1:
            print(f"[Step {step:4d}] Dist: {distance:.2f}m | AngleErr: {np.degrees(angle_error):+.1f}°")
        
        # 목표 도착 확인
        if info.get('goal_reached', False):
            goal_reached = True
            print(f"\n[Step {step}] ✓ 목표 도착 감지!")
            break
        
        # 충돌 시 중단 (장애물 없으므로 벽 충돌만 가능)
        if info.get('collision', False):
            print(f"\n[Step {step}] ✗ 충돌 발생: {info.get('collision_type', 'unknown')}")
            break
    
    # 결과 출력
    print("=" * 60)
    print("테스트 결과")
    print("=" * 60)
    
    final_pos = np.array(info.get('robot_pos', [0, 0]))
    final_dist = np.linalg.norm(final_pos - test_goal)
    
    print(f"목표 위치: [{test_goal[0]:.2f}, {test_goal[1]:.2f}]")
    print(f"최종 위치: [{final_pos[0]:.2f}, {final_pos[1]:.2f}]")
    print(f"최종 거리: {final_dist:.3f}m")
    print(f"goal_reached 반환값: {info.get('goal_reached', False)}")
    
    if goal_reached:
        print("\n✓ SUCCESS: 목표 도착 감지 정상 작동!")
    else:
        # 거리 기반 수동 확인
        if final_dist < 0.3:
            print("\n⚠ WARNING: 거리상 도착했으나 goal_reached가 False입니다.")
            print("   → _compute_reward()의 도착 판정 로직을 확인하세요.")
        else:
            print(f"\n✗ FAILURE: 목표에 도달하지 못함 (거리: {final_dist:.2f}m)")
    
    print("=" * 60)
    
    # 잠시 대기 후 종료
    print("\n3초 후 종료...")
    import time
    time.sleep(3)
    
    env.close()

if __name__ == "__main__":
    main()
