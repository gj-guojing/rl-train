# import
import numpy as np
from target import TargetEnv
from utils.cmd import *
from utils.math import *

class TargetComEnv(TargetEnv):
    """ Inherits TargetEnv class
    Uses center of mass and inverse kinematics to improve reward function

    Args:
        TargetEnv (obj): target balance reinforcement learning environment class
    """
    def __init__(self, render_mode=None):
        super().__init__(render_mode)

    def make(self, frame_skip=25, render_mode=False, target=None):
        return super().make(frame_skip, render_mode, target)
    
    def set_rand_target(self):
        return super().set_rand_target()
    
    def reset(self, seed=None):
        return super().reset(seed)
    
    def cal_reward(self, obs, action):
        """ Overrides super.cal_reward
        """
        reward = self.step_reward
        return reward
    
    def cal_isdone(self, obs):
        return super().cal_isdone(obs)
    
    def step(self, action):
        return super().step(action)
    
    def render(self):
        return super().render()
    
    def close(self):
        return super().close()