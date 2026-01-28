import sys
import os

# Add the project root directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import yaml
import numpy as np
import torch
import cv2
from collections import deque
from src.env.isaac_env import IsaacEnv
from src.agents.td3_agent import TD3


class PathVisualizer:
    """실시간 경로 시각화 (테스트용)"""
    def __init__(self, arena_min=-2.5, arena_max=2.5):
        self.canvas_size = 600
        self.arena_min = arena_min
        self.arena_max = arena_max
        self.arena_size = arena_max - arena_min
        self.scale = self.canvas_size / self.arena_size
        self.center = self.canvas_size // 2
        
        self.odom_path = deque(maxlen=5000)
        self.window_name = 'Test - Path Visualization'
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 600, 600)
    
    def world_to_pixel(self, x, y):
        px = int(self.center + x * self.scale)
        py = int(self.center - y * self.scale)
        return px, py
    
    def update(self, robot_pos, robot_yaw, goal_pos, static_obstacles, dynamic_obstacles, lidar_data, episode_num, step, reward):
        """시각화 업데이트"""
        # 경로에 추가
        self.odom_path.append([robot_pos[0], robot_pos[1]])
        
        # 점프 감지 (리셋)
        if len(self.odom_path) >= 2:
            dist = np.linalg.norm(np.array(self.odom_path[-1]) - np.array(self.odom_path[-2]))
            if dist > 0.5:
                self.odom_path = deque([self.odom_path[-1]], maxlen=5000)
        
        # 캔버스 초기화
        canvas = np.ones((self.canvas_size, self.canvas_size, 3), dtype=np.uint8) * 40
        
        # 그리드
        for i in range(-3, 4):
            px, _ = self.world_to_pixel(i, 0)
            cv2.line(canvas, (px, 0), (px, self.canvas_size), (60, 60, 60), 1)
            _, py = self.world_to_pixel(0, i)
            cv2.line(canvas, (0, py), (self.canvas_size, py), (60, 60, 60), 1)
        
        # 경계 표시
        for bound in [self.arena_min, self.arena_max]:
            px, _ = self.world_to_pixel(bound, 0)
            cv2.line(canvas, (px, 0), (px, self.canvas_size), (100, 100, 100), 2)
            _, py = self.world_to_pixel(0, bound)
            cv2.line(canvas, (0, py), (self.canvas_size, py), (100, 100, 100), 2)
        
        # 정적 장애물 (빨간색)
        for obs_pos in static_obstacles:
            px, py = self.world_to_pixel(obs_pos[0], obs_pos[1])
            cv2.circle(canvas, (px, py), int(0.15 * self.scale), (0, 0, 255), -1)
        
        # 동적 장애물 (노란색)
        for obs_pos in dynamic_obstacles:
            px, py = self.world_to_pixel(obs_pos[0], obs_pos[1])
            cv2.circle(canvas, (px, py), int(0.15 * self.scale), (0, 255, 255), -1)
        
        # 경로
        if len(self.odom_path) >= 2:
            for i in range(len(self.odom_path) - 1):
                start = self.world_to_pixel(self.odom_path[i][0], self.odom_path[i][1])
                end = self.world_to_pixel(self.odom_path[i+1][0], self.odom_path[i+1][1])
                cv2.line(canvas, start, end, (0, 255, 0), 2)
        
        # 목표
        gx, gy = self.world_to_pixel(goal_pos[0], goal_pos[1])
        cv2.circle(canvas, (gx, gy), int(0.3 * self.scale), (0, 255, 100), 3)
        cv2.drawMarker(canvas, (gx, gy), (0, 255, 100), cv2.MARKER_CROSS, 15, 2)
        
        # 로봇
        rx, ry = self.world_to_pixel(robot_pos[0], robot_pos[1])
        cv2.circle(canvas, (rx, ry), int(0.2 * self.scale), (255, 100, 0), -1)
        
        # LiDAR 시각화 (파란색 선)
        if lidar_data is not None:
            num_rays = len(lidar_data)
            # 전방 180도 (-90 ~ +90)
            angles = np.linspace(-np.pi/2, np.pi/2, num_rays)
            for i in range(num_rays):
                dist = lidar_data[i]
                # 로봇 방향(yaw)을 고려한 레이 각도
                angle = angles[i] + robot_yaw
                
                # 레이 끝점 계산
                ex = robot_pos[0] + dist * np.cos(angle)
                ey = robot_pos[1] + dist * np.sin(angle)
                
                px, py = self.world_to_pixel(ex, ey)
                cv2.line(canvas, (rx, ry), (px, py), (255, 255, 0), 1)
        
        # 정보 표시
        dist = np.sqrt((robot_pos[0]-goal_pos[0])**2 + (robot_pos[1]-goal_pos[1])**2)
        cv2.putText(canvas, f"TEST MODE", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(canvas, f"Episode: {episode_num}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(canvas, f"Step: {step}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(canvas, f"Robot: ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)
        cv2.putText(canvas, f"Goal: ({goal_pos[0]:.2f}, {goal_pos[1]:.2f})", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1)
        cv2.putText(canvas, f"Dist: {dist:.2f}m", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(canvas, f"Reward: {reward:.2f}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        cv2.imshow(self.window_name, canvas)
        cv2.waitKey(1)
    
    def close(self):
        cv2.destroyAllWindows()


def test(args):
    """학습된 모델을 로드하고 테스트합니다."""
    
    # 설정 파일 로드
    config_path = args.config
    if not os.path.isabs(config_path):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(base_dir, args.config)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # USD 경로 설정
    usd_path = config['env']['usd_path']
    if not os.path.isabs(usd_path):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        usd_path = os.path.join(base_dir, usd_path)
    
    # 테스트 모드는 항상 GUI 모드 (headless=False)
    headless = args.headless
    
    # 환경 생성
    env = IsaacEnv(usd_path=usd_path, config=config['env'], headless=headless)
    
    # 시드 설정
    env.reset(seed=args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    # TD3 정책 초기화
    td3_config = config['td3'].copy()
    for key in ['state_dim', 'action_dim', 'max_action', 'batch_size', 'start_timesteps', 'max_timesteps']:
        if key in td3_config: del td3_config[key]
    
    policy = TD3(state_dim, action_dim, max_action, **td3_config)
    
    # 체크포인트 로드
    checkpoint_path = args.checkpoint
    if not os.path.isabs(checkpoint_path):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        checkpoint_path = os.path.join(base_dir, checkpoint_path)
    
    # 파일 존재 확인
    if not os.path.exists(checkpoint_path + "_actor"):
        print(f"[Error] 체크포인트를 찾을 수 없습니다: {checkpoint_path}")
        print(f"  - 필요한 파일: {checkpoint_path}_actor, {checkpoint_path}_critic")
        print(f"\n[Hint] 사용 가능한 체크포인트 찾기:")
        
        # runs 디렉토리에서 체크포인트 검색
        runs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
        if os.path.exists(runs_dir):
            for root, dirs, files in os.walk(runs_dir):
                for f in files:
                    if f.endswith("_actor"):
                        cp_path = os.path.join(root, f.replace("_actor", ""))
                        print(f"  - {cp_path}")
        env.close()
        return
    
    print(f"[Test] 체크포인트 로드: {checkpoint_path}")
    policy.load(checkpoint_path)
    
    # 시각화 초기화
    visualizer = None
    if args.visualize:
        arena = config['env'].get('arena', {"x_min": -2.5, "x_max": 2.5})
        visualizer = PathVisualizer(arena["x_min"], arena["x_max"])
        print("[Test] Path Visualization Enabled")
        cv2.waitKey(1)
    
    # 테스트 통계
    total_rewards = []
    total_successes = 0
    total_collisions = 0
    
    print(f"\n[Test] 테스트 시작 - 에피소드 수: {args.num_episodes}")
    print(f"[Test] Headless: {headless}")
    print("=" * 60)
    
    for episode in range(args.num_episodes):
        state, info = env.reset()
        done = False
        episode_reward = 0
        episode_steps = 0
        
        while not done:
            episode_steps += 1
            
            # 정책에서 행동 선택 (탐험 노이즈 없음)
            action = policy.select_action(np.array(state))
            
            # 행동 수행
            next_state, reward, done, truncated, info = env.step(action)
            
            # 시각화 업데이트
            if visualizer is not None and episode_steps % 2 == 0:
                # 정적 장애물
                static_obstacles = []
                static_positions = getattr(env, '_static_positions', [])
                for pos in static_positions:
                    static_obstacles.append([pos[0], pos[1]])
                
                # 동적 장애물
                dynamic_obstacles = []
                for obs in getattr(env, '_dynamic_obstacles', []):
                    if hasattr(obs, 'get_world_pose'):
                        pos, _ = obs.get_world_pose()
                        dynamic_obstacles.append([pos[0], pos[1]])
                
                # LiDAR 데이터 가져오기 (마지막 36개)
                lidar_data = None
                if len(state) > 10:
                    lidar_data = state[10:]
                
                visualizer.update(
                    info.get('robot_pos', [0, 0]),
                    info.get('robot_yaw', 0.0),
                    info.get('goal', [0, 0]),
                    static_obstacles,
                    dynamic_obstacles,
                    lidar_data,
                    episode + 1,
                    episode_steps,
                    episode_reward
                )
            
            state = next_state
            episode_reward += reward
            
            if done or truncated:
                break
        
        # 에피소드 결과 기록
        total_rewards.append(episode_reward)
        if info.get('goal_reached', False):
            total_successes += 1
            result = "🎯 SUCCESS"
        elif info.get('collision', False):
            total_collisions += 1
            result = "💥 COLLISION"
        else:
            result = "⏱️ TIMEOUT"
        
        print(f"[Episode {episode+1}/{args.num_episodes}] {result} | "
              f"Steps: {episode_steps} | Reward: {episode_reward:.2f} | "
              f"Dist: {info.get('distance', 0):.2f}")
    
    # 최종 결과 출력
    print("\n" + "=" * 60)
    print("[Test] 테스트 완료!")
    print("=" * 60)
    print(f"  총 에피소드: {args.num_episodes}")
    print(f"  성공: {total_successes} ({total_successes/args.num_episodes*100:.1f}%)")
    print(f"  충돌: {total_collisions} ({total_collisions/args.num_episodes*100:.1f}%)")
    print(f"  타임아웃: {args.num_episodes - total_successes - total_collisions}")
    print(f"  평균 보상: {np.mean(total_rewards):.2f} (±{np.std(total_rewards):.2f})")
    print("=" * 60)
    
    # 종료
    if visualizer:
        print("\n[Test] 시각화 창을 닫으려면 아무 키나 누르세요...")
        cv2.waitKey(0)
        visualizer.close()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="학습된 TD3 모델 테스트")
    parser.add_argument("--config", default="configs/config.yaml", help="설정 파일 경로")
    parser.add_argument("--checkpoint", required=True, help="체크포인트 경로 (예: runs/0127_18-30/checkpoint_100)")
    parser.add_argument("--num_episodes", default=10, type=int, help="테스트할 에피소드 수")
    parser.add_argument("--seed", default=0, type=int, help="랜덤 시드")
    parser.add_argument("--headless", action="store_true", help="Headless 모드 (GUI 없이)")
    parser.add_argument("--visualize", action="store_true", default=True, help="경로 시각화 활성화")
    args = parser.parse_args()
    
    test(args)
