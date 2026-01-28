import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import numpy as np

class CommandNode(Node):
    """속도 명령을 구독하고 환경으로 전달합니다."""
    def __init__(self, env):
        super().__init__('command_node')
        self.env = env
        self.subscription = self.create_subscription(
            Twist,
            '/robot/cmd_vel',
            self.listener_callback,
            10)
        self.subscription  # 사용되지 않는 변수 경고 방지

    def listener_callback(self, msg):
        # 선속도 및 각속도 추출
        linear_x = msg.linear.x
        angular_z = msg.angular.z
        
        # 환경으로 전달 (플레이스홀더)
        # TODO: IsaacEnv에 실제 제어 로직 구현
        # self.env.apply_action([linear_x, angular_z])
        # 현재는 패스
        pass
