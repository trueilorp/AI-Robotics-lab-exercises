
# import random
# import math
# import numpy as np
# from mcts_planner.dynamic import OmnidirectionalRobot

# np.random.seed(0)

# class Simulator():
# 	def __init__(self, params):
# 		self.params = params
# 		self.Q = np.diag([0.1, 1, 1, 1])
# 		self.R = np.diag([0.1, 0.1, 0.1, 0.1])
# 		self.dt = self.params['dt']
# 		self.n_actions = self.params['n_actions']
# 		self.omni_robot = OmnidirectionalRobot()
# 		# Position, velocities
# 		self.obstacles = [
# 			(np.array([1.60, -0.82]), np.array([0.0, 0.0]))]
# 		# first array: position of the robot, second array: velocity, in this case robot does not move

# 	def make_action(self, state):
# 		pass

# 	def take_action(self, x, x_d, u, obs_front, obs_back):
# 		x_dot = self.omni_robot.kinematic_model(x, u)
# 		x_new = self.euler_integrator(x, x_dot)
# 		#if self.state_constraint(x_new):
# 		r = self.reward(x_new, x_d, u, obs_front, obs_back)
# 		# else:
# 		#     r = -np.inf
# 		return x_new, r

# 	def try_action(self, x, u):
# 		x_dot = self.omni_robot.kinematic_model(x, u)
# 		x_new = self.euler_integrator(x, x_dot)
# 		return x_new

# 	def euler_integrator(self, x, x_dot):
# 		state = x + self.dt * x_dot
# 		return state

# 	def state_constraint(self, x):
# 		if x[1] >= 2 or x[2] >= 2 or x[3] >= 2:
# 			return False
# 		else:
# 			return True

# 	def compute_distance(self, obs_front, obs_back): # ostacoli davanti e dietro
# 		min_dist_front = min(obs_front)
# 		min_dist_back = min(obs_back)
# 		min_dist = min(min_dist_front, min_dist_back)
# 		if min_dist < 1.0:
# 			return 1/min_dist
# 		else:
# 			return min_dist
		

# 	def reward(self, x_new, x_d, u, obs_front, obs_back):
# 		state_cost = x_new
# 		penalty = self.velocity_obstacle_penalty(x_new, u, obstacle_radius = 0.5, robot_radius=0.2, )
# 		#dist = self.compute_distance(obs_front, obs_back)
# 		e = abs(x_d[0] - state_cost[0]) + abs(x_d[1] - state_cost[1]) + penalty
# 		#error_x = np.transpose(e) @ self.Q @ e #+ u.T @ self.R @ u
# 		#error_x = e * 1 * e  # + u.T @ self.R @ u
# 		#error_u = np.transpose(u) @ self.R @ u
# 		return -e
	

# 	def velocity_obstacle_penalty(self, robot_pos, action, obstacle_radius, robot_radius, dt=0.1):

# 		x, y, theta = robot_pos
# 		v, omega = action
# 		x_obs, y_obs = self.obstacles[0][0]
# 		# print("POS_OBSTACLE " + str(x_obs) + "  ##  " + str(y_obs))

# 		# Predict velocity vector
# 		vx = v * np.cos(theta)
# 		vy = v * np.sin(theta)

# 		vel = np.array([vx, vy])

# 		# Compute the Relative position obstacle -> robot
# 		obs_rel_x = x - x_obs
# 		obs_rel_y = y - y_obs
# 		obs_rel_pos = np.array([obs_rel_x, obs_rel_y])

# 		# Compute the Safety distance as sum of radius
# 		vel_obs = 0
# 		dr = vel_obs * dt
# 		safety_distance = robot_radius + obstacle_radius + dr

# 		# compute the distance to obstacle
# 		distance_to_obstacle = self.compute_distance(obs_back=obs_rel_pos, obs_front=obs_rel_pos)

# 		# Compute half-angle of the cone using the safety radius and distance
# 		semi_angle = np.arcsin(safety_distance/distance_to_obstacle)
# 		# print("HALF ANGLE:  " + str(semi_angle))
# 		theta_to_obstacle = np.arctan2(obs_rel_pos[1], obs_rel_pos[0])
# 		# This gives you an angle that tells the direction of the robot - obstacle without considering the moving of the robot

# 		# Comnpute the cone bounds adding/subtracting the angle to the obstacle and the half-angle
# 		left_bound = theta_to_obstacle  + semi_angle
# 		right_bound = theta_to_obstacle - semi_angle

# 		# Compute the  direction of motion with the arctan2 using vel 
# 		motion_angle = np.arctan2(vy, vx)
# 		# This gives you an angle that tells the direction the robot is currently moving, and it's used to check if that direction lies within the VO cone.

# 		# Normalize angles between -pi and pi
# 		def normalize_angle(a):
# 			return (a + np.pi) % (2 * np.pi) - np.pi
  
# 		left_bound = normalize_angle(left_bound)
# 		right_bound = normalize_angle(right_bound)
# 		motion_angle = normalize_angle(motion_angle)

# 		# Check if motion angle falls inside the cone
# 		inside_cone = False
# 		if np.all(left_bound > right_bound):
# 			# Cone crosses the -pi/pi boundary
# 			if np.all((motion_angle > left_bound)) or np.all((motion_angle < right_bound)):
# 				inside_cone = True
# 		else:
# 			if np.all(right_bound < motion_angle) and np.all(motion_angle < left_bound):
# 				inside_cone = True

# 		# Return penalty
# 		if inside_cone:
# 			return 1.0  # unsafe, small penalty
# 		else:
# 			return 0.0  # safe

import random
import math
import numpy as np
from mcts_planner.dynamic import OmnidirectionalRobot

np.random.seed(0)

class Simulator():
	def __init__(self, params):
		self.params = params
		self.Q = np.diag([0.1, 1, 1, 1])
		self.R = np.diag([0.1, 0.1, 0.1, 0.1])
		self.dt = self.params['dt']
		self.n_actions = self.params['n_actions']
		self.omni_robot = OmnidirectionalRobot()
		# Position, velocities
		self.obstacles = [
			(np.array([1.60, -0.82]), np.array([0.0, 0.0]))]
		# first array: position of the robot, second array: velocity, in this case robot does not move

	def make_action(self, state):
		pass

	def take_action(self, x, x_d, u, obs_front, obs_back):
		x_dot = self.omni_robot.kinematic_model(x, u)
		x_new = self.euler_integrator(x, x_dot)
		#if self.state_constraint(x_new):
		r = self.reward(x_new, x_d, u, obs_front, obs_back)
		# else:
		#     r = -np.inf
		return x_new, r

	def try_action(self, x, u):
		x_dot = self.omni_robot.kinematic_model(x, u)
		x_new = self.euler_integrator(x, x_dot)
		return x_new

	def euler_integrator(self, x, x_dot):
		state = x + self.dt * x_dot
		return state

	def state_constraint(self, x):
		if x[1] >= 2 or x[2] >= 2 or x[3] >= 2:
			return False
		else:
			return True

	def compute_distance(self, obs_front, obs_back):  # ostacoli davanti e dietro
		# CORRETTO: calcola distanza euclidea invece di usare min()
		dist_front = np.linalg.norm(obs_front)
		dist_back = np.linalg.norm(obs_back)
		min_dist = min(dist_front, dist_back)
		if min_dist < 1.0 and min_dist > 1e-6:
			return 1 / min_dist
		else:
			return min_dist

	def reward(self, x_new, x_d, u, obs_front, obs_back):
		state_cost = x_new
		penalty = self.velocity_obstacle_penalty(
			x_new, u, obstacle_radius=0.5, robot_radius=0.2)
		e = abs(x_d[0] - state_cost[0]) + abs(x_d[1] - state_cost[1]) + penalty
		return -e

	def velocity_obstacle_penalty(self, robot_pos, action, obstacle_radius, robot_radius, dt=0.1):
		x, y, theta = robot_pos
		v, omega = action
		x_obs, y_obs = self.obstacles[0][0]

		# Predict velocity vector
		vx = v * np.cos(theta)
		vy = v * np.sin(theta)
		vel = np.array([vx, vy])

		# Compute relative position obstacle -> robot
		obs_rel_x = x - x_obs
		obs_rel_y = y - y_obs
		obs_rel_pos = np.array([obs_rel_x, obs_rel_y])

		# Compute safety distance
		vel_obs = 0
		dr = vel_obs * dt
		safety_distance = robot_radius + obstacle_radius + dr

		distance_to_obstacle = np.linalg.norm(obs_rel_pos)
		distance_to_obstacle = max(distance_to_obstacle, 1e-6)

		ratio = min(1.0, safety_distance / distance_to_obstacle)
		semi_angle = np.arcsin(ratio)

		theta_to_obstacle = np.arctan2(obs_rel_pos[1], obs_rel_pos[0])
		left_bound = theta_to_obstacle + semi_angle
		right_bound = theta_to_obstacle - semi_angle

		# Compute direction of motion
		motion_angle = np.arctan2(vy, vx)

		# Normalize angles between -pi and pi
		def normalize_angle(a):
			return (a + np.pi) % (2 * np.pi) - np.pi

		left_bound = normalize_angle(left_bound)
		right_bound = normalize_angle(right_bound)
		motion_angle = normalize_angle(motion_angle)

		# Check if motion angle falls inside the cone
		inside_cone = False
		if left_bound > right_bound:
			# Cone crosses the -pi/pi boundary
			if (motion_angle > left_bound) or (motion_angle < right_bound):
				inside_cone = True
		else:
			if (right_bound < motion_angle) and (motion_angle < left_bound):
				inside_cone = True

		# Return penalty
		if inside_cone:
			return 1.0  # unsafe, small penalty
		else:
			return 0.0  # safe
