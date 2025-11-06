import rclpy
from rclpy.node import Node
import rclpy.qos

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.wait_for_message import wait_for_message
import numpy as np

from multi_agent_rl.robot import Robot
from functools import partial

import sys

from multi_agent_rl.MADDPG import MADDPG
from transforms3d.euler import euler2quat, quat2euler

import time

import os
target_dir = "/home/ubuntu/colcon_ws/src/multi_agent_rl/multi_agent_rl"
os.chdir(target_dir)
print("Cartella corrente:", os.getcwd())

class Args:
	seed = 1
	learning_rate = 3e-3
	buffer_size = 1e6
	gamma = .99
	tau = .005
	batch_size = 256
	exploration_noise = .1
	n_ep = 50000
	learn_delay = 2
	update_delay = 2
	noise_clip = .5
	actor_hidden = 64
	critic_hidden = 64
	mod_params = ""
	sub_policy = 1
	out_act = "sigmoid"
	par_sharing = False
	net_type = "MLP"
args = Args()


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

POS_NORMALIZATION = 1 # 6.5

class MARL(Node):

	def __init__(self):
		super().__init__('marl')

		# /parameter_events
		# /robot1/cmd_vel
		# /robot1/image
		# /robot1/odom
		# /robot1/scan
		# /robot2/cmd_vel
		# /robot2/image
		# /robot2/odom
		# /robot2/scan
		# /robot3/cmd_vel
		# /robot3/image
		# /robot3/odom
		# /robot3/scan
		# /rosout
		# /simTime1465231
		# /simTime1465324
		# /simTime1465368
		# /tf

		print("\nStart...")
		self.robot_names = ["robot1", "robot2", "robot3"]

		# Publishers
		self.publishers_ = {
			name: self.create_publisher(Twist, f"{name}/cmd_vel", 1)
			for name in self.robot_names
		}

		# Subscribers
		for name in self.robot_names:
			self.create_subscription(
				Odometry,
				f"{name}/odom",
				partial(self.odom_callback, robot_name=name),
				rclpy.qos.qos_profile_sensor_data
			)

		# Goals
		self.goal_1 = [0.7, 0.12]
		self.goal_2 = [-0.6, -1.50]
		self.goal_3 = [4.2, -2.13]

		# Robot
		self.robots = {
			"robot1": Robot("robot1", self.goal_1),
			"robot2": Robot("robot2", self.goal_2),
			"robot3": Robot("robot3", self.goal_3)
		}

		# Threshold to reach the goal
		self.eps = 0.3

		# Policy
		n_agents = 3
		self.actor_dim = 18
		actor_dims = [self.actor_dim, self.actor_dim, self.actor_dim] # per ogni robot ho 18 valori perchè questo quello che si aspetta in input il mio modello che carico dalla cartella nets
		action_dim = [5,5,5] # Continuous action per agent: [0, 1]*5  -->  [no_action, move_left, move_right, move_down, move_up]
		
		# env_class= simple_spread_v3
		env_name = "simple_spread_v3"
		if env_name == "simple_spread_v3":
			params = "_Base"
			args.critic_hidden = 256
			args.actor_hidden = 64
			args.out_act ="sigmoid"

		print("\nCreate actor network...")
		# /home/ubuntu/colcon_ws/src/multi_agent_rl/multi_agent_rl/nets/simple_spread_v3_Base/agent_0_actor_policy0.pth
		self.maddpg = MADDPG(actor_dims, sum(actor_dims)+sum(action_dim), n_agents, action_dim, chkpt_dir="nets", scenario=f"/{env_name}{params}", args=args)

		self.INFERENCE = True
		self.MAX_EPISODES = 300
		policy_name = "" # "" (empty string) for good model or "_-31" for bad model
		if self.INFERENCE:
			self.maddpg.load_checkpoint(policy_name)

		timer_period = 0.1 # seconds
		self.timer = self.create_timer(timer_period, self.control_loop)

	def action_to_direction(self, action):
		# print("Action" + str(action))
		# action = [no_action, move_left, move_right, move_down, move_up]
		
		move_left = action[1]
		move_right = action[2]
		move_down = action[3]
		move_up = action[4]
		
		dx = move_right - move_left  # right is +x, left is -x
		dy = move_up - move_down     # up is +y, down is -y

		direction = np.array([dx, dy])
		
		# Normalize if magnitude > 1
		norm = np.linalg.norm(direction)
		if norm > 1e-3:
			direction /= norm
		else:
			direction = np.array([0.0, 0.0])

		return direction

	def direction_to_diff_drive(self, direction, heading=0.0):
		# Get desired angle from direction
		if np.linalg.norm(direction) < 1e-3:
			return 0.0, 0.0

		desired_angle = np.arctan2(direction[1], direction[0])
		angle_diff = desired_angle - heading
		angle_diff = np.arctan2(np.sin(angle_diff), np.cos(angle_diff))  # wrap

		v = np.clip(np.linalg.norm(direction), 0, 1)
		omega = np.clip(angle_diff, -1, 1) * 2.28  # scale to angular velocity bounds

		return v, omega

	def action_to_diff_drive(self, action, heading=0.0):
		direction = self.action_to_direction(action)
		v, omega = self.direction_to_diff_drive(direction, heading)
		return v, omega

	def control_loop(self):

		# Controllo quando tutti i robot hanno raggiunto destinazione
		robots_to_move = [name for name in self.robot_names if not self.robots[name].reached_goal]
		print("\nRobot non in goal: " + str(robots_to_move))
		if not robots_to_move:
			return

		k = np.random.randint(0, 1)
		robots_pos = {name: self.robots[name].pos for name in self.robot_names if self.robots[name].pos is not None}

		raw_obs = []
		for name in self.robot_names:
			
			pos = self.robots[name].pos
			rot = self.robots[name].orientation
			twist_angular = self.robots[name].twist_angular
			twist_linear = self.robots[name].twist_linear

			if pos is None or twist_linear is None or twist_angular is None:
				continue
			
			# get relative landmarks pos
			rel_landmarks_pos = []
			for landmark in [self.goal_1, self.goal_2, self.goal_3]:
				rel_landmarks_pos.extend((np.array(landmark) - np.array(pos[:2])) / POS_NORMALIZATION)

			# get relative pos
			rel_pos = []
			for robot_pose_name in robots_pos:
				if robot_pose_name != name:
					rel_pos.extend((np.array(robots_pos[robot_pose_name][:2]) - np.array(pos[:2])) / POS_NORMALIZATION) # prendo solo x e y

			# array 1D per agente
			obs = np.concatenate([ # TESTATO CHE VA CON VEL PRIMA DI POS
				
				np.array(twist_linear[:2]).flatten() / 1.0,  # vel
				np.array(pos[:2]).flatten() / POS_NORMALIZATION, # pos	
				# np.array(twist_angular[:2]).flatten(), # vel --> questa non ci va l'ho già testata 
				np.array([self.robots[name].goal_x - pos[0], self.robots[name].goal_y - pos[1]]) / POS_NORMALIZATION,
				# np.array(rel_landmarks_pos),                 # landmark_rel_positions (6)			
				np.array(rel_pos) # other agents pos
			]).astype(np.float32)
			# array 1D per agente
			# obs = np.concatenate([
			# 	np.array(twist_linear[:2]).flatten(),        # self_vel (2)
			# 	np.array(pos[:2]).flatten() / POS_NORMALIZATION, # self_pos (2)
			# 	np.array(rel_landmarks_pos),                 # landmark_rel_positions (6)
			# 	np.array(rel_pos)                      # other_agent_rel_positions (4)
			# 	# Total: 2 + 2 + 6 + 4 = 14 dimensions (if no communication is used)
			# ]).astype(np.float32)

			if len(obs) < self.actor_dim:
				obs = np.pad(obs, (0, self.actor_dim - len(obs)), 'constant') # padding fino a self.actor_dim
				
			raw_obs.append(obs)
		# print("#############################")
		# print(raw_obs[0])
		# print("#############################")


		if len(raw_obs) != 0:
			actions = self.maddpg.choose_action(raw_obs, k=k, eval=self.INFERENCE, max_ep=self.MAX_EPISODES, WANDB=False)
		
			# ora pubblica le azioni per ogni robot
			for idx, name in enumerate(self.robot_names):
				if self.robots[name].reached_goal is False:
					pos = self.robots[name].pos # ricalcolo la posizione
					rot = self.robots[name].orientation
					
					# compute rotation
					rot = quaternion_to_euler([rot[0], rot[1], rot[2], rot[3]])  # radians
					# robot_heading = np.arctan2(self.robots[name].goal_y - pos[1], self.robots[name].goal_x - pos[0])
					robot_heading = rot[2]  # yaw in radians
					# robot_heading = 0.0
					# robot_heading = np.arctan2(np.sin(robot_heading), np.cos(robot_heading))  # wrap angle

					# prendo l'azione corrispondente
					print("Actions:" + str(actions)) 
					action = actions[idx] # Action:[[1.000000e+00 2.404102e-26 1.000000e+00 7.432376e-12 1.000000e+00]]
					action = action[0] # prendo solo il primo elemento dato che è una lista fatta così: [[....]], perchè viene considerato un robot alla volta
					# action = (action == action.max()).astype(float) # one-hot vector

					# publish command velocity
					v, omega = self.action_to_diff_drive(action=action, heading=robot_heading)
					print(f"Heading: {robot_heading:.2f}")
					# print(f"{name}: pos={self.robots[name].pos}, goal=({self.robots[name].goal_x},{self.robots[name].goal_y}), reached_goal={self.robots[name].reached_goal}")
					print(f"action={action}, v={v}, omega={omega}")

					twist = Twist()
					twist.linear.x = v      # velocità lineare 
					twist.linear.y = 0.0
					twist.linear.z = 0.0
					twist.angular.x = 0.0
					twist.angular.y = 0.0
					twist.angular.z = omega # velocità angolare
					self.publishers_[name].publish(twist)

			# stop condition
			for r_name in self.robot_names:
				pos_rob_x, pos_rob_y = self.robots[r_name].pos[0], self.robots[r_name].pos[1]
				goal_rob_x, goal_rob_y = self.robots[r_name].goal_x, self.robots[r_name].goal_y
				print(str(r_name) + " -- position: " + str(self.robots[r_name].pos[0]) + " " + str(self.robots[r_name].pos[1]))
				print(str(r_name) + " -- goal to reach position: " + str(self.robots[r_name].goal_x) + " " + str(self.robots[r_name].goal_y))
				if abs(pos_rob_x - goal_rob_x) < self.eps and abs(pos_rob_y - goal_rob_y) < self.eps:
					print("\n ---------------------- Stop " + str(r_name) + " ---------------------- \n")
					twist = Twist()
					twist.linear.x = 0.0
					twist.linear.y = 0.0
					twist.linear.z = 0.0
					twist.angular.x = 0.0
					twist.angular.y = 0.0
					twist.angular.z = 0.0
					self.publishers_[r_name].publish(twist)
					self.robots[r_name].reached_goal = True
			
	def odom_callback(self, msg, robot_name: str):
		self.robots[robot_name].SetRobot(msg)

	def shutdown_handler(self):
		for name in self.robot_names:
			twist = Twist()
			twist.linear.x = 0.0
			twist.linear.y = 0.0
			twist.angular.z = 0.0
			self.publishers_[name].publish(twist)
		print("All robots stopped on shutdown.")


def main(args=None):
	rclpy.init(args=args)

	marl_class = MARL()
		  
	rclpy.spin(marl_class)

	# Destroy the node explicitly
	# (optional - otherwise it will be done automatically
	# when the garbage collector destroys the node object)
	marl_class.destroy_node()
	rclpy.shutdown()

if __name__ == '__main__':
	main()