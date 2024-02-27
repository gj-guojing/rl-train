# import
import numpy as np
from envs.real import RealEnv
from utils.cmd import *

class RealTIPEnv(RealEnv):
    def __init__(self, render_mode=None):
        super().__init__(render_mode)

    def make(self, frame_skip=25, render_mode=False):
        super().make(frame_skip, render_mode)
    
    def reset(self, seed=None):
        # self.obs, _info = super().reset(seed)
        # state = np.array([*self.obs, *self.obs]).astype(np.float32)
        obs, _info = super().reset(seed)
        state = np.array(obs).astype(np.float32)
        
        return state, {}
    
    def cal_reward(self, obs, action):
        rpy_penalty = - 0.2 * (obs[0] + obs[1] + obs[2] - 1.5708)**2
        height_penalty = - 5 * ((obs[6] - 0)**2 + (obs[7] - 0.725)**2)
        torque_penalty = - 0.5 * (action[0]**2 + action[1]**2)
        reward = rpy_penalty + height_penalty + torque_penalty + self.step_reward
        print(rpy_penalty, height_penalty, torque_penalty, reward)

        return reward
    
    def cal_isdone(self, obs):
        isdone = False
        if (
            (abs(obs[6]) >= 0.4)                   # x offset check
            or (obs[7] <= 0.2)                     # y height check
            # or (abs(obs[2] - 1.5708) >= 1.5708)  # rpy check
            or (self.time_step >= self.step_max)   # max step check
        ):   
            isdone = True
            print('epi_step:', self.time_step, '  epi_reward:', self.epi_reward)

        return isdone  
    
    def step(self, action):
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