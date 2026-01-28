import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import numpy as np

class RobotStateNode(Node):
    """로봇의 오도메트리, 포즈, 목표 위치를 ROS2 토픽으로 발행합니다."""
    def __init__(self, env):
        super().__init__('robot_state_node')
        self.env = env
        self.odom_pub = self.create_publisher(Odometry, '/robot/odometry', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/robot/pose_stamped', 10) 
        # 시각화 토픽
        self.vis_pose_pub = self.create_publisher(Float32MultiArray, '/robot_pose', 10)
        self.vis_cylinder_pub = self.create_publisher(Float32MultiArray, '/cylinder_coords', 10)
        self.vis_goal_pub = self.create_publisher(Float32MultiArray, '/goal_position', 10)
        
        self.timer = self.create_timer(0.1, self.publish_state)

    def publish_state(self):
        # Isaac 환경에서 로봇 상태 가져오기
        robot_pos = getattr(self.env, '_get_robot_position', lambda: np.array([0.0, 0.0]))()
        
        # /robot_pose 발행 (Float32MultiArray [x, y])
        vis_pose_msg = Float32MultiArray()
        vis_pose_msg.data = [float(robot_pos[0]), float(robot_pos[1])]
        self.vis_pose_pub.publish(vis_pose_msg)
        
        # /goal_position 발행
        goal = getattr(self.env, '_goal', np.array([2.0, 2.0]))
        goal_msg = Float32MultiArray()
        goal_msg.data = [float(goal[0]), float(goal[1])]
        self.vis_goal_pub.publish(goal_msg)
        
        # /cylinder_coords 발행 (Float32MultiArray [x1, y1, x2, y2...])
        obstacles = getattr(self.env, '_obstacles', [])
        
        cyl_coords = []
        for obs in obstacles:
            if hasattr(obs, 'get_world_pose'):
                pos, _ = obs.get_world_pose()
                cyl_coords.extend([float(pos[0]), float(pos[1])])
        
        if cyl_coords:
            vis_cyl_msg = Float32MultiArray()
            vis_cyl_msg.data = cyl_coords
            self.vis_cylinder_pub.publish(vis_cyl_msg)

        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'world'
        pose.pose.position.x = float(robot_pos[0])
        pose.pose.position.y = float(robot_pos[1])
        pose.pose.position.z = 0.0
        pose.pose.orientation.w = 1.0
        self.pose_pub.publish(pose)

        odom = Odometry()
        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id = 'world'
        odom.pose.pose = pose.pose
        self.odom_pub.publish(odom)
