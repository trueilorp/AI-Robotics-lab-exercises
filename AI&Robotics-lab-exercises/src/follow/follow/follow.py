import rclpy
from rclpy.node import Node
import rclpy.qos

from std_msgs.msg import String
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan, Imu
import numpy as np

import time
import threading

# Il codice seguente permette al robot di inseguire e fermarsi in prossimità dell'ostacolo più vicino (yellow cube, muro, ecc.) 

class Follow(Node):

    def __init__(self):
        super().__init__('follow_node')

        # definition of publisher and subscriber object to /cmd_vel and /scan 
        self.publisher_ = self.create_publisher(Twist, '/cmd_vel', 1)
        self.subscription = self.create_subscription(LaserScan, '/scan', self.laser_callback, rclpy.qos.qos_profile_sensor_data)

        self.angle_min = 0
        self.angle_increment = 0
        self.min_angle = 0
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.ranges = []
        # list of distance in angles range
        self.range_view = []
        # list of rays angles in angles range
        self.angle_view = []
        self.stop = False
        timer_period = 0.1  # seconds

        self.timer = self.create_timer(timer_period, self.control_loop)


    # loop each 0.1 seconds
    def control_loop(self):
        msg_pub = Twist()
        msg_pub.linear.x  = self.linear_vel
        msg_pub.angular.z = self.angular_vel
        self.publisher_.publish(msg_pub)
        #self.get_logger().info(f'{self.min_angle},{self.linear_vel},{msg_pub.angular.z}')

    def stop_robot(self):
        self.stop = True
        
    # called each time new message is published
    def laser_callback(self, msg):

        # stop robot when shutdown node
        if self.stop:
            self.linear_vel = 0.0
            self.angular_vel = 0.0

            msg_pub = Twist()
            msg_pub.linear.x  = 0.0
            msg_pub.angular.z = 0.0
            self.publisher_.publish(msg_pub)
            return
        
        self.range_view.clear()
        self.angle_view.clear()
        
        self.len_ranges = len(msg.ranges)
        # check sanity of ranges array
        if self.len_ranges < 100:
            self.get_logger().info(f'Invalid ranges array {self.len_ranges}')
            self.linear_vel = 0.0
            self.angular_vel = 0.0
            return

        self.ranges = np.array(msg.ranges)

        # Reorder the ranges array
        ordered_ranges = (
            list(self.ranges[330:360]) +  # Indices 330 to 359
            list(self.ranges[120:240]) +  # Indices 120 to 239
            list(self.ranges[119::-1]) +  # Indices 119 to 0 (reversed)
            list(self.ranges[240:330])    # Indices 240 to 329
        )

        ordered_ranges = list(reversed(ordered_ranges))
        
        self.ranges = ordered_ranges

        # Write your code here

        self.angle_increment = msg.angle_increment

        self.angles = list(np.arange(msg.angle_min, msg.angle_max, self.angle_increment))

        # boolean array of rays [-45, 45] degrees
        #front_view = np.logical_or(self.angles > -np.pi/4, self.angles < np.pi/4)

        #self.range_view = list(self.ranges[front_view])
        #self.angle_view = list(self.angles[front_view])
        #first 45 elements of the array and the last 45 elements of the array
        self.range_view = self.ranges[:45] + self.ranges[-45:]
        self.angle_view = self.angles[:45] + self.angles[-45:]

        #self.get_logger().info(f"{len(self.ranges)},{len(self.angles)},{len(self.range_view)},{len(self.angle_view)}")

        min_index = np.argmin(self.range_view)
        min_dist = self.range_view[min_index]
        self.angle_min = self.angle_view[min_index]

        # transform angle higher than 315 degrees to negative angle
        if min_index > 44:
            self.angle_min -= 2*np.pi

        self.linear_vel = np.clip(min_dist**2,0,1)
        self.angular_vel = np.sign(self.angle_min) * self.angle_min**2

        if abs(self.angle_min) < 0.1:
            self.angular_vel = 0.0

        if min_dist < 0.5:
            self.linear_vel = 0.0
            self.angular_vel = 0.0

        #self.linear_vel =  0.0
        #self.angular_vel= 0.0

        self.get_logger().info(f"{np.argmin(msg.ranges)} "
                        f"{np.argmin(ordered_ranges)} "
                        #f"{self.angles[np.argmin(self.ranges)]:.4f} "
                        #f"{self.angle_view[min_index]:.4f} "
                        #f"A: {self.angle_min:.4f} rad, "
                        #f"D: {min_dist:.4f} m, "
                        #f"LV: {self.linear_vel:.4f} m/s "
                        #f"AV: {self.angular_vel:.4f} rad/s "
        )
        #self.get_logger().info("--------------------------")


def main(args=None):
    rclpy.init(args=args)

    follow_node = Follow()

    t = threading.Thread(target=rclpy.spin, args=[follow_node])
    t.start()

    try:
        while rclpy.ok():
            time.sleep(5)
    except KeyboardInterrupt:
        follow_node.stop_robot()
        time.sleep(0.5)

    # Destroy the node explicitly

    follow_node.destroy_node()
    rclpy.shutdown()

    t.join()


if __name__ == '__main__':
    main()

