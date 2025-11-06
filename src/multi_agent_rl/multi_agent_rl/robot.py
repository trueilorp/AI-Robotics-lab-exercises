class Robot():

    def __init__(self, name, goal_coords):
        
        self.name = name
        self.twist_linear = None 
        self.twist_angular = None
        self.pos = None  
        self.orientation = None

        # set your desired goal: 
        self.goal_x = goal_coords[0]
        self.goal_y = goal_coords[1]

        self.reached_goal = False
        # # linear velocity is costant set your value
        # self.linear_velocity = 0 # to comment
        
        # # ang_vel is in rad/s, so we rotate 5 deg/s [action0, action1, action2]
        # self.angular_velocity = 0 # to comment 
        
        print("\nRobot " + str(self.name) + " initialized")

    def SetRobot(self, msg):

        self.pos = (
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z
        )

        self.orientation = (
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w
        )

        self.twist_linear = (
            msg.twist.twist.linear.x,
            msg.twist.twist.linear.y,
            msg.twist.twist.linear.z
        )

        self.twist_angular = (
            msg.twist.twist.angular.x,
            msg.twist.twist.angular.y,
            msg.twist.twist.angular.z
        )