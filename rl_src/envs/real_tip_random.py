# import
import numpy as np
from envs.real_tip import RealTIPEnv
from utils.cmd import *

class RealTIPEnv(RealTIPEnv):
    def __init__(self, render_mode=None):
        super().__init__(render_mode)
       
    def make(self, frame_skip=25, render_mode=False):
        super().make(frame_skip, render_mode)
    
    def reset(self, seed=None):
        return super().reset(seed)
    
    def cal_reward(self, obs, action):
        return super().cal_reward(obs, action)
    
    def cal_isdone(self, obs):
        return super().cal_isdone(obs)
    
    def step(self, action):
        ## TODO: randomize sensor data, torque and time step
        self.time_step += 1
        action_ = self.torque * action  # real torque
        msg = self.rws.sendCmd(cmd(action_, self.frame_skip, 0), success_callback_new)  # simu with sire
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