"""
실시간 경로 시각화 ROS2 노드
OpenCV를 사용하여 로봇 경로, 장애물, 목표 지점을 시각화합니다.
Arena 크기: -2.5 ~ 2.5 (5m x 5m)
"""
import rclpy
from rclpy.node import Node
import numpy as np
import cv2
from collections import deque
from std_msgs.msg import Float32MultiArray

class PathVisualizer(Node):
    def __init__(self):
        super().__init__('path_visualizer')
        self.maxlen = 10000
        self.odom_path = deque(maxlen=self.maxlen)
        self.window_name = 'Path Visualization'
        
        # 창 생성
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 800, 800)
        
        # 토픽 구독
        self.pose_sub = self.create_subscription(
            Float32MultiArray, '/robot_pose', self.pose_cb, 10)
        self.cylinder_sub = self.create_subscription(
            Float32MultiArray, '/cylinder_coords', self.cylinder_cb, 10)
        self.goal_sub = self.create_subscription(
            Float32MultiArray, '/goal_position', self.goal_cb, 10)
        
        # 상태 변수
        self.cylinder_coords = []
        self.pose = [0.0, 0.0]
        self.goal = [2.0, 2.0]  # 기본 목표
        
        # 시각화 설정 (arena 크기 반영: -2.5 ~ 2.5)
        self.canvas_size = 800
        self.arena_min = -2.5
        self.arena_max = 2.5
        self.arena_size = self.arena_max - self.arena_min  # 5.0
        self.scale = self.canvas_size / self.arena_size  # 160 pixels per meter
        self.center = self.canvas_size // 2  # 캔버스 중앙
        
        # 주기적 업데이트 타이머
        self.timer = self.create_timer(0.05, self.visualize_path)  # 20Hz
        
        self.get_logger().info(f"Path Visualizer 초기화 완료 (arena: {self.arena_size}m, scale: {self.scale:.1f})")
    
    def pose_cb(self, msg):
        """로봇 위치 콜백"""
        if len(msg.data) >= 2:
            self.pose = [msg.data[0], msg.data[1]]
    
    def cylinder_cb(self, msg):
        """장애물 좌표 콜백"""
        coords = []
        for i in range(0, len(msg.data), 2):
            if i + 1 < len(msg.data):
                coords.append([msg.data[i], msg.data[i+1]])
        self.cylinder_coords = coords
    
    def goal_cb(self, msg):
        """목표 위치 콜백"""
        if len(msg.data) >= 2:
            self.goal = [msg.data[0], msg.data[1]]
    
    def world_to_pixel(self, x, y):
        """월드 좌표를 픽셀 좌표로 변환"""
        px = int(self.center + x * self.scale)
        py = int(self.center - y * self.scale)  # y축 반전
        return px, py
    
    def visualize_path(self):
        """경로 시각화"""
        # 경로에 현재 위치 추가
        self.odom_path.append([self.pose[0], self.pose[1]])
        
        # 점프 감지 (에피소드 리셋)
        if len(self.odom_path) >= 2:
            current_pos = np.array(self.odom_path[-1])
            last_pos = np.array(self.odom_path[-2])
            dt_dist = np.linalg.norm(current_pos - last_pos)
            if dt_dist >= 0.5:  # 0.5m 이상 점프하면 리셋
                new_start = self.odom_path[-1]
                self.odom_path = deque([new_start], maxlen=self.maxlen)
        
        # 캔버스 초기화 (어두운 회색 배경)
        canvas = np.ones((self.canvas_size, self.canvas_size, 3), dtype=np.uint8) * 40
        
        # 그리드 그리기
        grid_color = (60, 60, 60)
        for i in range(-3, 4):
            px, py = self.world_to_pixel(i, 0)
            cv2.line(canvas, (px, 0), (px, self.canvas_size), grid_color, 1)
            _, py = self.world_to_pixel(0, i)
            cv2.line(canvas, (0, py), (self.canvas_size, py), grid_color, 1)
        
        # 원점 축
        ox, oy = self.world_to_pixel(0, 0)
        cv2.line(canvas, (ox, 0), (ox, self.canvas_size), (80, 80, 80), 2)
        cv2.line(canvas, (0, oy), (self.canvas_size, oy), (80, 80, 80), 2)
        
        # 장애물 그리기 (빨간색 원)
        for coord in self.cylinder_coords:
            px, py = self.world_to_pixel(coord[0], coord[1])
            radius = int(0.15 * self.scale)  # 0.15m 반경
            cv2.circle(canvas, (px, py), radius, (0, 0, 255), -1)  # 채움
            cv2.circle(canvas, (px, py), radius, (0, 0, 180), 2)   # 테두리
        
        # 경로 그리기 (녹색)
        if len(self.odom_path) >= 2:
            for i in range(len(self.odom_path) - 1):
                start = self.world_to_pixel(self.odom_path[i][0], self.odom_path[i][1])
                end = self.world_to_pixel(self.odom_path[i+1][0], self.odom_path[i+1][1])
                cv2.line(canvas, start, end, (0, 255, 0), 2)
        
        # 목표 지점 (녹색 원)
        gx, gy = self.world_to_pixel(self.goal[0], self.goal[1])
        cv2.circle(canvas, (gx, gy), int(0.3 * self.scale), (0, 255, 100), 3)
        cv2.drawMarker(canvas, (gx, gy), (0, 255, 100), cv2.MARKER_CROSS, 20, 2)
        
        # 로봇 현재 위치 (파란 원)
        rx, ry = self.world_to_pixel(self.pose[0], self.pose[1])
        cv2.circle(canvas, (rx, ry), int(0.2 * self.scale), (255, 100, 0), -1)
        cv2.circle(canvas, (rx, ry), int(0.2 * self.scale), (255, 150, 50), 2)
        
        # 정보 텍스트
        cv2.putText(canvas, f"Robot: ({self.pose[0]:.2f}, {self.pose[1]:.2f})", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(canvas, f"Goal: ({self.goal[0]:.2f}, {self.goal[1]:.2f})", 
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100), 1)
        
        dist = np.sqrt((self.pose[0]-self.goal[0])**2 + (self.pose[1]-self.goal[1])**2)
        cv2.putText(canvas, f"Distance: {dist:.2f}m", 
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        cv2.imshow(self.window_name, canvas)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    path_visualizer = PathVisualizer()
    try:
        rclpy.spin(path_visualizer)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        path_visualizer.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
