import math
import time

import numpy as np


from nav_msgs.msg import Odometry
import rclpy
from geometry_msgs.msg import Twist, Point
from rclpy.qos import QoSProfile
from sensor_msgs.msg import LaserScan
import rclpy.qos
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

from math import pi

def quaternion_to_euler(q):
	# q: [x, y, z, w]
	x, y, z, w = q[0], q[1], q[2], q[3]

	t0 = +2.0 * (w * x + y * z)
	t1 = +1.0 - 2.0 * (x * x + y * y)
	roll_x = np.arctan2(t0, t1)

	t2 = +2.0 * (w * y - z * x)
	t2 = +1.0 if t2 > +1.0 else t2
	t2 = -1.0 if t2 < -1.0 else t2
	pitch_y = np.arcsin(t2)

	t3 = +2.0 * (w * z + x * y)
	t4 = +1.0 - 2.0 * (y * y + z * z)
	yaw_z = np.arctan2(t3, t4)

	return roll_x, pitch_y, yaw_z

class TurtleBot3():

    def __init__(self):
        
        
        #qos = QoSProfile(depth=10)
        # self.node = rclpy.create_node('turtlebot3_DDQN_node')
        self.lidar_msg = LaserScan()
        self.odom_msg = Odometry()
        # set your desired goal: 
        self.goal_x, self.goal_y = -0.777, 1.176 # this is for simulation change for real robot

        # linear velocity is costant set your value
        self.linear_velocity = 0.2  # to comment
        
        # ang_vel is in rad/s, so we rotate 5 deg/s [action0, action1, action2]
        self.angular_velocity = [0.0, -2.20, 2.20] # to comment 


        # self.r = rclpy.spin_once(self.node,timeout_sec=0.25)

        
        print("Robot initialized")

    def SetLaser(self, msg):
        self.lidar_msg = msg

    def SetOdom(self, msg):
        self.odom_msg = msg

    def stop_tb(self):
        self.pub.publish(Twist())


    

    def get_odom(self):
        
        # read odometry pose from self.odom_msg (for domuentation check http://docs.ros.org/en/noetic/api/nav_msgs/html/msg/Odometry.html)
        # save in point variable the position
        # save in rot variable the rotation
        
        point = self.odom_msg.pose.pose.position
        rot = self.odom_msg.pose.pose.orientation

        self.rot_ = quaternion_to_euler([rot.x, rot.y, rot.z, rot.w]) # self.rot_ = (roll, pitch, yaw)  --> tutti e tre gli angoli in radianti
        
        # restituisco posizione e rot normalizzato [-1, 1]
        return point, np.rad2deg(self.rot_[2]) / 180 # restituisco il terzo elemento della tupla, quindi la rotazione sull'asse z, la trasformo in gradi e normalizzo
        # Se il robot è rivolto a est (yaw = 90°):

    def get_scan(self):
        
        scan_val = []
        # read lidar msg from self.lidar_msg and save in scan variable
        scan = self.lidar_msg.ranges

        # normalize numbers of the array
        for i in range(len(scan)):       # cast limit values (0, Inf) to usable floats
            if scan[i] == float('Inf'):
                scan[i] = 3.5
            elif math.isnan(scan[i]):
                scan[i] = 0
            scan[i] /= 3.5

        # get the rays like training if the network accept 3 (7) rays you have to keep the same number
        # I suggesto to create a list of desire angles and after get the rays from the ranges list  
        # save the result in scan_val list
        
        # TODO

        num_rays = 7 
        fov_deg = 180 # campo visivo

        start_angle_deg = -fov_deg / 2 # -90
        end_angle_deg = fov_deg / 2 # 90
        step_deg = fov_deg / (num_rays - 1) # 30 gradi
        desired_angles_deg = [start_angle_deg + i * step_deg for i in range(num_rays)]
        
        # Converti in radianti
        desired_angles_rad = [math.radians(a) for a in desired_angles_deg]
        print("Ranges: " + str(self.lidar_msg.ranges))
        scan_val = []
        for angle in desired_angles_rad:
            # Trova indice più vicino all'angolo desiderato
            print("Angle increment: " + str(self.lidar_msg.angle_increment))
            if self.lidar_msg.angle_increment == 0.0:
                index = 0
            else:
                index = int(round((angle - self.lidar_msg.angle_min) / self.lidar_msg.angle_increment))
            # Limita l'indice dentro i confini della lista ranges
            index = max(0, min(index, len(self.lidar_msg.ranges) - 1))
            # Prendi la distanza corrispondente
            if len(self.lidar_msg.ranges) != 0:
                scan_val.append(self.lidar_msg.ranges[index])


        # scan_val alla fine sarà una cosa simile a : scan_val = [1.0, 0.71, 0.29, 0.14, 0.0, 1.0, 0.57]
        # ranges ha per ogni angolo la distanza dagli oggetti vicini, io mi tengo solo la distanza degli angoli che mi interessano, infatti quando runno testing.py noto che il robot si muove di 30° minimo
        return scan_val

    def get_goal_info(self, tb3_pos, tb3_rot): # tb3_rot è la direzione in gradi normalizzata tra 0 e 1

        # compute distance euclidean distance use self.goal_x/y pose and tb3_pose.x/y
        distance = np.sqrt((self.goal_x - tb3_pos.x) ** 2 + (self.goal_y - tb3_pos.y) ** 2)

        # compute the heading using atan2 of delta y and x
        heading = np.arctan2(self.goal_y - tb3_pos.y, self.goal_x - tb3_pos.x)

        # subtract the actual robot rotation to heading
        heading = heading - tb3_rot # MAYBE TO COMMENT

        # save in distance and heading the value
        
        # we round the distance dividing by 2.8 under the assumption that the max distance between 
        # two points in the environment is approximately 3.3 meters, e.g. 3m
        # return heading in deg
        return distance/2.8, np.rad2deg(heading) / 180     
        
    def move(self, action, pub):
        # stop robot
        if action == -1:
            pub.publish(Twist())
        else:
            # check action 0: move forward 1: turn left 2: turn right
            # save the linear velocity in target_linear_velocity
            # save the angular velocity in target_angular_velocity
            if action == 0:
                target_linear_velocity = 0.2
                target_angular_velocity = 0.0
            elif action == 1:
                target_linear_velocity = 2.20
                target_angular_velocity = 1.0
            else: # action == 2
                target_linear_velocity = -2.20
                target_angular_velocity = -1.0

            twist = Twist() 
            twist.linear.x = target_linear_velocity
            twist.linear.y = 0.0
            twist.linear.z = 0.0
                            
            twist.angular.x = 0.0
            twist.angular.y = 0.0
            twist.angular.z = target_angular_velocity

            # angular.z > 0: rotazione antioraria → il robot gira a sinistra.
            # angular.z < 0: rotazione oraria → il robot gira a destra.
            # angular.z = 0: nessuna rotazione → va dritto.

            print("Twist: " + str(twist))
            pub.publish(twist)
