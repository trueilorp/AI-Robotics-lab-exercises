import rclpy
from rclpy.node import Node
import rclpy.qos

from std_msgs.msg import String
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan, Imu, Image
import numpy as np
from cv_bridge import CvBridge
import cv2
import time
import threading

class CameraFollow(Node):

    def __init__(self):
        super().__init__('camera_follow_node')
        self.publisher_ = self.create_publisher(Twist, '/cmd_vel', 1)
        self.subscription = self.create_subscription(Image, '/image', self.camera_callback, rclpy.qos.qos_profile_sensor_data)
        self.angle_min = 0
        self.angle_increment = 0
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.ranges = []
        self.range_view = []
        self.angle_view = []
        self.stop = False
        self.bridge = CvBridge()
        timer_period = 0.1  # seconds
        self.timer = self.create_timer(timer_period, self.timer_callback)

    def timer_callback(self):
        msg_pub = Twist()
        msg_pub.linear.x  = self.linear_vel
        msg_pub.angular.z = self.angular_vel
        print("Angular vel", self.angular_vel)
        self.publisher_.publish(msg_pub)

    def stop_robot(self):
        self.stop = True
        
    def camera_callback(self, msg):
        if self.stop:
            self.linear_vel = 0.0
            self.angular_vel = 0.0

            # msg_pub = Twist()
            # msg_pub.linear.x  = 0.0
            # msg_pub.angular.z = 0.0
            # self.publisher_.publish(msg_pub)
            return
        
        # Convert ROS Image message to OpenCV image
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8') # funzionne di briddge = CvBridge()

        # Convert the image to HSV color space ((hue, saturation, and value)
        hsv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)

        # Define the yellow color range
        lower_yellow = np.array([29, 100, 100])
        upper_yellow = np.array([30, 255, 255])

        # Threshold the HSV image to get only yellow colors
        mask = cv2.inRange(hsv_image, lower_yellow, upper_yellow)
        yellow_regions = cv2.bitwise_and(cv_image, cv_image, mask=mask) # copio cv_image, applico biitwise solo sulle regioni dove la maschera è != 0
 
        # Find contours in the mask 
        # cerco i contorni nelle zone di pixel gialli, siccome findContours lavora solo con immagini in grayscale, converto prima
        imgray = cv2.cvtColor(yellow_regions, cv2.COLOR_BGR2GRAY)
        ret, thresh = cv2.threshold(imgray, 127, 255, 0)
        contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        # print(contours)

        if contours:
            # Find the largest contour (assuming it's the yellow cube)
            largest_contour = max(contours, key=cv2.contourArea) #  calcolo l'area del contorno più grande, quindi del cubo
            x, y, w, h = cv2.boundingRect(largest_contour)
            cx = x + w // 2 # calcolo centro del rettangolo, cosi se è spostato dx il robot deve girare a dx
            cy = y + h // 2

            # Estimate distance to cube
            focal_length = 104 # stimata
            real_cube_width = 0.9
            distance = (real_cube_width * focal_length) / w
            # È una proporzione lineare -> larghezza reale : distanza reale = larghezza in pixel : focale in pixel 
            print(f'Detected yellow cube at distance: {distance:.2f} meters')

            # Proportional controller for angular velocity
            img_center_x = cv_image.shape[1] / 2
            error_x = cx - img_center_x # you're only modifying the x component of linear_vel because in 
                                        # most ground robot or differential drive robot navigation setups (e.g., TurtleBot, mobile bases), the robot:
            Kp_ang = -0.002
            self.angular_vel = Kp_ang * error_x

            # Proportional controller for linear velocity
            if distance >= 1:
                Kp_lin = 1.5
                self.linear_vel = np.clip(Kp_lin * (distance - 1), 0, 1)
            else:
                self.linear_vel = 0.0
                self.angular_vel = 0.0
        else:
            self.linear_vel = 0.0
            self.angular_vel = 0.0
            print('Yellow cube not detected')


def main(args=None):
    rclpy.init(args=args)

    camera_follow_node = CameraFollow()

    t = threading.Thread(target=rclpy.spin, args=[camera_follow_node])
    t.start()

    try:
        while rclpy.ok():
            time.sleep(5)
    except KeyboardInterrupt:
        camera_follow_node.stop_robot()
        time.sleep(0.5)

    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    camera_follow_node.destroy_node()
    rclpy.shutdown()

    t.join()


if __name__ == '__main__':
    main()

#https://answers.ros.org/question/370071/how-to-get-obstacle-distance-and-angle-by-using-lidar/