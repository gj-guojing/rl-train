# import
import numpy as np
from envs.real_tip import RealTIPEnv
from utils.cmd import *

class RealTIPRandomEnv(RealTIPEnv):
    def __init__(self, render_mode=None):
        super().__init__(render_mode)
       
    def make(self, frame_skip=25, render_mode=False):
        super().make(frame_skip, render_mode)
        self.fs_std = 1
    
    def reset(self, seed=None):
        self.time_step = 0
        self.epi_reward = 0
        # randomize initial position
        _position = [np.random.uniform(-0.05, 0.05), np.random.uniform(-0.005, 0.005), np.random.uniform(-0.005, 0.005)]  # 1 deg = 0.017 rad // 0.01 rad = 0.57 deg
        # _position = [-0.2, 0.4, -0.2]
        # p1 = np.random.uniform(-0.2, 0.2)
        # p2 = - np.sign(p1) * np.random.uniform(0, 0.4)
        # p3 = np.random.uniform(-0.05, 0.05) - p1 - p2
        # _position = [p1, p2, p3]
        
        obs_list = np.array(self.rws.sendCmd(cmd(reset=1, position=_position), success_callback_new)).astype(np.float32)  # reset sire
        # re-organize order of obs
        obs = [*obs_list, 0, 0]
        state = np.array(obs).astype(np.float32)

        return state, {}
    
    def cal_reward(self, obs, action):
        return super().cal_reward(obs, action)
    
    def cal_isdone(self, obs):
        return super().cal_isdone(obs)
    
    def step(self, action):
        ## TODO: randomize sensor data, torque and time step
        self.time_step += 1

        _action = self.torque * action
        # # randomize torque
        # _action = self.torque * action * np.random.uniform(0.9, 1.1)

        # # randomize fs
        _frame_skip = np.round(np.random.normal(self.frame_skip, self.fs_std))  
        # print("frame skip:", _frame_skip)

        # # randomize delay
        _delay = np.random.randint(0, 5)
        # print("delay:", _delay)

        # # send msg with randomization
        msg = self.rws.sendCmd(cmd(action=_action, step=_frame_skip, delay=_delay), success_callback_new)  # simu with sire
        # msg = self.rws.sendCmd(cmd(action=_action), success_callback_new)  # simu with sire
        
        # self.obs_ = [*msg, *action]  # dim=14
        # state = np.array([*self.obs_, *self.obs]).astype(np.float32)  # dim=28
        state = np.array([*msg, *action]).astype(np.float32)
        reward = self.cal_reward(state, action)
        self.epi_reward += reward
        isdone = self.cal_isdone(state)   
        # update to save obs buffer
        # self.obs = self.obs_

        return state, reward, isdone, False, {}

    def render(self):
        return super().render()
    
    def close(self):
        return super().close()