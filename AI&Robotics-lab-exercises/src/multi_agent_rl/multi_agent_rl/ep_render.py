#!/usr/bin/env python3

import torch
import torch.nn.functional as F
from pettingzoo.mpe import simple_spread_v3
from MADDPG import MADDPG
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme()

import os
target_dir = "/home/ubuntu/colcon_ws/src/multi_agent_rl/multi_agent_rl"
os.chdir(target_dir)
print("Cartella corrente:", os.getcwd())

def dict_to_list(a):
    groups = []
    for item in a:
        groups.append(list(item.values()))
    return  groups



class Args:
    seed = 1
    env_id = simple_spread_v3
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


ONE_NODE_OUT = False
test_env = False
env_class= simple_spread_v3
env_name = "simple_spread_v3"

env = env_class.parallel_env(max_cycles = 25,  continuous_actions=True, render_mode="human")#rgb_array render_mode="human",


INFERENCE = True
MAX_EPISODES = 300000
observations, infos = env.reset(seed=111)

seed = 55
args = Args()

if env_name == "simple_spread_v3":
    params = "_Base"
    args.critic_hidden = 256
    args.actor_hidden = 64
    args.out_act ="sigmoid"

policy_name = "" #"" (empty string) for good model or "_-31" for bad model
n_agents = env.num_agents
actor_dims = []
actor_dims = []
action_dim = []

comm_type ="Base"

for i in range(n_agents):
    actor_dims.append(env.observation_space(env.agents[i]).shape[0])
    action_dim.append(env.action_space(env.agents[i]).shape[0])  # comm_channels is the comunication channel
critic_dims = sum(actor_dims)

maddpg = MADDPG(actor_dims, critic_dims+sum(action_dim), n_agents, action_dim, chkpt_dir="nets", scenario=f"/{env_name}{params}", args=args)

if INFERENCE:
    maddpg.load_checkpoint(policy_name)

tot_actions = []
tot_obs = []
frames=[]

#agent color and log message on render (Works on modified env)
env.unwrapped.world.entities[0].color=(0,0,255)
env.unwrapped.world.entities[1].color=(0,255,0)
env.unwrapped.world.entities[2].color=(255,0,0)
env.unwrapped.world.entities[0].message=None
env.unwrapped.world.entities[1].message=None
env.unwrapped.world.entities[2].message=None

print("Env unwrapped: ")

for i in range(1):
    k = np.random.randint(0, args.sub_policy)
    observations, infos = env.reset(seed=seed+i)
    # print("OBS:" + str(observations))
    observations = list(observations.values())
    
    while env.agents:
        print("\nObservations: " + str(observations))
        actions = maddpg.choose_action(observations, k=k, eval=INFERENCE, ep=i, max_ep=MAX_EPISODES, WANDB=False)
        # print("Actions: " + str(actions))
        tot_actions.append(actions)
        tot_obs.append(observations)
        
    
        actions_dict = {agent:action[0].reshape(-1) for agent, action in zip(env.agents, actions)}
        print(actions_dict)
        # quit()
        # print("quit")
        data = env.step(actions_dict)
        data_processed = dict_to_list(data)
        obs_, rewards, terminations, truncations, info = data_processed
        done = (terminations or truncations)
        observations = obs_
        frames.append(env.render())
        
env.close()


#save gif, it needs render_mode="rgb_arrey"

# import numpy as np
# import cv2
# size = 700, 700
# duration = 1
# fps = 10

# data = np.array(frames)

# import imageio

# # Assuming you have a list of frames (e.g., 'frames' from your code)
# imageio.mimsave(f'Presentazione_mat/video/output_{seed}_{comm_key}.gif', data, duration=0.1)  # Adjust duration as needed
