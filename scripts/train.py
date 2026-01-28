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
from torch.utils.tensorboard import SummaryWriter
from src.env.isaac_env import IsaacEnv
from src.agents.td3_agent import TD3
from src.utils.replay_buffer import ReplayBuffer


class PathVisualizer:
    """실시간 경로 시각화 (ROS2 없이 직접 OpenCV 사용)"""
    def __init__(self, arena_min=-2.5, arena_max=2.5):
        self.canvas_size = 600
        self.arena_min = arena_min
        self.arena_max = arena_max
        self.arena_size = arena_max - arena_min
        self.scale = self.canvas_size / self.arena_size
        self.center = self.canvas_size // 2
        
        self.odom_path = deque(maxlen=5000)
        self.window_name = 'Path Visualization'
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 600, 600)
    
    def world_to_pixel(self, x, y):
        # NaN 체크
        if np.isnan(x) or np.isnan(y):
            return self.center, self.center
        px = int(self.center + x * self.scale)
        py = int(self.center - y * self.scale)
        return px, py
    
    def update(self, robot_pos, robot_yaw, goal_pos, static_obstacles, dynamic_obstacles, lidar_data, episode_num, step, reward, total_steps=0):
        """시각화 업데이트"""
        # NaN 체크 - 유효하지 않은 위치면 건너뜀
        if np.isnan(robot_pos[0]) or np.isnan(robot_pos[1]):
            return
        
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
        cv2.putText(canvas, f"Episode: {episode_num}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(canvas, f"Step: {step}", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(canvas, f"Total Steps: {total_steps}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(canvas, f"Robot: ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)
        cv2.putText(canvas, f"Goal: ({goal_pos[0]:.2f}, {goal_pos[1]:.2f})", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1)
        cv2.putText(canvas, f"Dist: {dist:.2f}m", (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(canvas, f"Reward: {reward:.2f}", (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        cv2.imshow(self.window_name, canvas)
        cv2.waitKey(1)
    
    def close(self):
        cv2.destroyAllWindows()


def train(args):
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
    
    # 실행 설정 (Config 우선, 없으면 Args 사용)
    run_config = config.get('run', {})
    headless = run_config.get('headless', args.headless)
    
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
    replay_buffer = ReplayBuffer(state_dim, action_dim)

    # 로깅 설정 - 절대 경로 사용
    log_dir = args.log_dir
    if not os.path.isabs(log_dir):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        log_dir = os.path.join(base_dir, log_dir)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    print(f"[Train] TensorBoard 로그 디렉토리: {log_dir}")
    
    # 시각화 초기화 (headless가 아닐 때만)
    # 시각화 초기화
    visualizer = None
    enable_visualization = run_config.get('enable_visualization', True)
    if enable_visualization:
        arena = config['env'].get('arena', {"x_min": -2.5, "x_max": 2.5})
        visualizer = PathVisualizer(arena["x_min"], arena["x_max"])
        visualizer = PathVisualizer(arena["x_min"], arena["x_max"])
        print("[Train] Path Visualization Enabled")
        cv2.waitKey(1) # 창 생성 대기
    
    state, info = env.reset()
    
    # 초기 상태 시각화
    if visualizer:
        # LiDAR 데이터 가져오기
        lidar_data = None
        if len(state) > 10:
            lidar_data = state[10:]
            
        # 초기 정보 가져오기 (reset에서는 info가 반환되지 않으므로 임시 값 사용하거나 env에서 가져옴)
        # IsaacEnv.reset()은 (obs, info)를 반환하도록 되어있으나, 현재 코드에서는 _get_observation()만 호출함.
        # 따라서 env._get_observation() 호출 직후의 상태를 가정.
        # 정확히는 env.reset()이 info를 반환해야 함. gym api 준수.
        
        # 임시로 robot_pos 등은 0으로 두거나 env 내부 변수 접근
        robot_pos = env._get_robot_position() if hasattr(env, '_get_robot_position') else np.array([0,0])
        
        # yaw 계산
        yaw = info.get('robot_yaw', 0.0)
            
        visualizer.update(
            info.get('robot_pos', [0, 0]),
            yaw,
            info.get('goal', [0, 0]),
            [], # static
            [], # dynamic
            lidar_data,
            0, 0, 0
        )

    done = False
    episode_reward = 0
    episode_timesteps = 0
    episode_num = 0
    total_collisions = 0
    total_successes = 0

    print(f"[Train] 학습 시작 - max_timesteps: {config['td3']['max_timesteps']}")
    print(f"[Train] Arena: {config['env'].get('arena', {})}")
    print(f"[Train] Headless: {headless}")
    print(f"[Train] Visualization: {enable_visualization}")

    for t in range(int(config['td3']['max_timesteps'])):
        episode_timesteps += 1

        # 행동 선택
        # 첫 번째 에피소드: 직접 목표로 향함 (검증용)
        if episode_num == 0:
            # 목표 방향으로 향하는 간단한 비례 제어
            robot_pos = info.get('robot_pos', [0, 0])
            robot_yaw = info.get('robot_yaw', 0)
            goal = info.get('goal', [0, 0])
            
            # 목표까지의 각도 계산
            dx = goal[0] - robot_pos[0]
            dy = goal[1] - robot_pos[1]
            target_angle = np.arctan2(dy, dx)
            
            # 각도 오차
            angle_error = target_angle - robot_yaw
            # -pi ~ pi 범위로 정규화
            while angle_error > np.pi: angle_error -= 2 * np.pi
            while angle_error < -np.pi: angle_error += 2 * np.pi
            
            # 비례 제어로 각속도 결정 (Kp = 2.0)
            angular_action = np.clip(2.0 * angle_error / np.pi, -1.0, 1.0)
            action = np.array([1.0, angular_action])  # 전진 + 방향 조정
        elif t < config['td3']['start_timesteps']:
            action = env.action_space.sample()
        else:
            action = (
                policy.select_action(np.array(state))
                + np.random.normal(0, max_action * 0.1, size=action_dim)
            ).clip(-max_action, max_action)

        # 행동 수행
        next_state, reward, done, truncated, info = env.step(action)
        done_bool = float(done) if episode_timesteps < env._max_steps else 0

        # 리플레이 버퍼에 저장
        replay_buffer.add(state, action, next_state, reward, done_bool)

        # 시각화 업데이트
        if visualizer is not None and episode_timesteps % 2 == 0:  # 매 2스텝마다 업데이트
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
                info.get('robot_yaw', 0.0), # info에 yaw 추가 필요
                info.get('goal', [0, 0]),
                static_obstacles,
                dynamic_obstacles,
                lidar_data,
                episode_num,
                episode_timesteps,
                episode_reward,
                t + 1  # total_steps
            )

        state = next_state
        episode_reward += reward

        # 에이전트 학습
        # 에이전트 학습
        if t >= config['td3']['start_timesteps']:
            train_metrics = policy.train(replay_buffer, config['td3']['batch_size'])
            
            # 학습 지표 로깅
            if train_metrics:
                writer.add_scalar('critic_loss', train_metrics['critic_loss'], episode_num)
                writer.add_scalar('av_Q', train_metrics['avg_Q'], episode_num)
                writer.add_scalar('max_Q', train_metrics['max_Q'], episode_num)

        if done or truncated:
            # 통계 업데이트
            if info.get('collision', False):
                total_collisions += 1
            if info.get('goal_reached', False):
                total_successes += 1
            
            # 로깅
            writer.add_scalar('reward', episode_reward, episode_num)
            writer.flush() # 데이터 즉시 기록
            
            success_rate = total_successes / (episode_num + 1) * 100
            collision_rate = total_collisions / (episode_num + 1) * 100
            
            print(f"[Ep {episode_num+1}] T: {t+1} Steps: {episode_timesteps} "
                  f"Reward: {episode_reward:.2f} Dist: {info.get('distance', 0):.2f} "
                  f"Success: {success_rate:.1f}% Collision: {collision_rate:.1f}%")
            
            
            
            # 리셋
            state, info = env.reset()
            done = False
            episode_reward = 0
            episode_timesteps = 0
            episode_num += 1

            # 모델 저장
            if episode_num % 100 == 0:
                # 디렉토리가 없으면 생성
                os.makedirs(args.log_dir, exist_ok=True)
                policy.save(f"{args.log_dir}/checkpoint_{episode_num}")
                print(f"[Train] 체크포인트 저장: {args.log_dir}/checkpoint_{episode_num}")

    # 종료
    if visualizer:
        visualizer.close()
    env.close()
    writer.close()
    print("[Train] 학습 완료!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml", help="설정 파일 경로")
    parser.add_argument("--seed", default=0, type=int, help="랜덤 시드")
    parser.add_argument("--headless", action="store_true", help="Headless 모드 (GUI 없이)")
    parser.add_argument("--log_dir", default="runs", help="로그 디렉토리")
    args = parser.parse_args()
    
    # 날짜/시간 기반 로그 디렉토리 생성 (예: runs/0521_05-35)
    from datetime import datetime
    timestamp = datetime.now().strftime("%m%d_%H-%M")
    args.log_dir = os.path.join(args.log_dir, timestamp)
    
    print(f"[Train] 로그 디렉토리: {args.log_dir}")
    
    train(args)
