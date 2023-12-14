# import
import gymnasium as gym
from gymnasium import spaces
import websocket as ws
import webbrowser as wb
import numpy as np

from utils.cmd_utils import *

class TargetGymEnv(gym.Env):

    def __init__(self, render_mode=None):

        # dims    
        self.action_space_dim = 2
        self.observation_space_dim = 12
        # spaces
        self.action_space = spaces.Box(low=-1, high=1, shape=(self.action_space_dim, ), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.observation_space_dim, ), dtype=np.float32)  
        # time
        self.total_time = 5   

    def make(self, frame_skip=25, render_mode=False, target=None):
        
        # websocket connect
        self.websocket = ws.WebSocket()
        self.websocket.connect("ws://127.0.0.1:5868")
        self.rws = RobotSocket(self.websocket)      
        # set frame skip and time
        self.frame_skip = frame_skip
        self.step_max = int(1000 * self.total_time / frame_skip)
        self.step_reward = 0.5  # to be modified
        # set max torque
        self.torque = 10
        # render
        if render_mode:
            self.render()

        # set target
        self.isRandTarget = True
        if target != None:
            self.x_target, self.y_target = target[0], target[1]
            self.isRandTarget = False

        return None

# //-------------------------------------------------------------------------------------------------------//
# //三个杆件，最后一根连杆上有一个质量
# //模型示意：
# //                                    
# //                                       * (body)
# //                                      /
# //                                     /  link_3
# //                           joint_2  o
# //                                   /
# //                                  /  link_2
# //                        joint_1  o                           y
# //                                /                            ^
# //                               /  link_1                     | 
# //                     joint_0  o                              *---> x
# //                            ground
# //
# //-------------------------------------------------------------------------------------------------------//

# action = [motion_0 (joint_1), motion_1 (joint_2)]

# obs = [general_motion_x, general_motion_y, general_motion_yaw,
#        general_motion_v_x, general_motion_v_y, general_motion_w_z,
#        joint_1_p, joint_2_p, joint_1_v, joint_2_v,
#        joint_1_f, joint_2_f]

# init_obs = [0.0, 1.2, 1.570796326794896, 
#             0.0, 0.0, 0.0, 
#             0.0, 0.0, 0.0, 0.0, 
#             0.0, 0.0]

    def set_rand_target(self, target):

        theta = np.random.uniform(0, 2 * np.pi)
        self.x_target = 0.2 * np.cos(theta)
        self.y_target = 1 + 0.2 * np.sin(theta)

        return None

    def reset(self, seed=None):

        self.step_num = 0
        self.epi_reward = 0
        obs = np.array(self.rws.sendCmd(cmd(reset=1), success_callback))\
            .astype(np.float32) # reset sire
        obs[10:12] = [0, 0]
        # random target
        if self.isRandTarget:
            self.set_rand_target()
        print([self.x_target, self.y_target])
        # 将target加入state
        # obs = np.array([*obs, self.x_target, self.y_target]).astype(np.float32)
        # self.action_buffer = np.array([0, 0])

        return obs, {}

    def cal_reward(self, obs, action):
        
        # target_difference_penalty = - 0.5 * ((obs[0] - self.x_target)**2 + \
        #                                       2*(obs[1] - self.y_target)**2) 
        target_difference_penalty = np.exp(- 50 * ((obs[0] - self.x_target) ** 2)) * \
                                    np.exp(- 50 * ((obs[1] - self.y_target) ** 2))
        # torque_penalty =  - 0.05 * (action[0]**2 + action[1]**2)
        torque_penalty = (1 - 0.2 * action[0] ** 2) * (1 - 0.2 * action[1] ** 2)
        # torque_change_penalty = -0.02 * ((action[0] - self.action_buffer[0])**2 + \
        #                                  (action[1] - self.action_buffer[1])**2)
        velocity_penalty = min(0.5 + 0.5 * np.exp(- 0.1 * (obs[8] ** 2)),
                               0.5 + 0.5 * np.exp(- 0.1 * (obs[9] ** 2)))
        # reward = target_difference_penalty + torque_penalty + self.step_reward
        reward = self.step_reward * target_difference_penalty *  torque_penalty * velocity_penalty
        print(target_difference_penalty, torque_penalty, velocity_penalty)

        return reward

    def cal_isdone(self, obs):

        isdone = False
        if (
            (abs(obs[0]) >= 0.4)                 # x offset check
            or (obs[1] <= 0.4 )                  # y height check
            or (abs(obs[2] - 1.5708) >= 1.5708)  # rpy check
            or (self.step_num >= self.step_max)  # max step check
        ):   
            isdone = True
            print('epi_step:', self.step_num, '  epi_reward:', self.epi_reward)

        return isdone    
    
    def step(self, action):

        self.step_num += 1
        action_ = self.torque * action  # real torque
        obs = np.array(self.rws.sendCmd(cmd(action_, self.frame_skip, 0), success_callback))\
            .astype(np.float32)  # simu with sire
        # add last action to the observation list:
        # can significantly improve the efficiency of training
        # WHY?
        obs[10:12] = action[0:2]
        # 将target加入state
        # obs = np.array([*obs, self.x_target, self.y_target]).astype(np.float32)
        reward = self.cal_reward(obs, action)
        # self.action_buffer = action
        self.epi_reward += reward
        isdone = self.cal_isdone(obs)   

        return obs, reward, isdone, False, {}
        
    def render(self):   

        # wb.open('localhost:8001')

        return None

    def close(self):  

        self.websocket.close()  # close connection with sire
        
        return None
