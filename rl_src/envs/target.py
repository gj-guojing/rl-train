# import
import numpy as np
from envs.base import BaseEnv
from utils.cmd import *

class TargetEnv(BaseEnv):  
    """ Inherits BaseEnv class.
    Defines a reinforcement learning environment to balanced at target point.

    Args:
        BaseEnv (obj): basic reinforcement learning environment class
    """      
    def __init__(self, render_mode=None):
        super().__init__(render_mode)

    def make(self, frame_skip=25, render_mode=False, target=None):
        """ Connects with sire and set parameters of dynamics simulation.

        Args:
            frame_skip (int, optional): length of a time step. Defaults to 25.
            render_mode (bool, optional): mode of render. Defaults to False.
            target (list, optional): given target of end. Defaults to None.
        """
        # superclass implement
        super().make(frame_skip, render_mode)
        # set target
        if target != None:
            self.target = target
            self.isRandTarget = False
        else:
            self.isRandTarget = True
        # set bonus
        self.bonus = 0.2
        # total time step 
        self.tts = 0

    def set_rand_target(self):
        """ Sets random target if target is not given.
        """
        theta = np.random.uniform(0, 2 * np.pi)
        _x = 0.2 * np.cos(theta)
        _y = 1 + 0.2 * np.sin(theta)
        self.target = [_x, _y]

    def reset(self, seed=None):
        """ Overrides super.reset method.
        """
        self.time_step = 0
        self.epi_reward = 0
        obs = np.array(self.rws.sendCmd(cmd(reset=1), success_callback))\
            .astype(np.float32) # reset sire
        obs[10:12] = [0, 0]
        # random target
        if self.isRandTarget:
            self.set_rand_target()
        print(self.target)

        return obs, {}

    def cal_reward(self, obs, action):
        """ Overrides super.cal_reward method.
        """
        # update tts 
        self.tts += 1
        target_penalty = 0.2 + 0.8 * np.exp(- 20 * (obs[0] - self.target[0]) ** 2 +
                                            - 20 * (obs[1] - self.target[1]) ** 2) 
        # precision bonus
        if (abs(obs[0] - self.target[0]) < 0.02) and (abs(obs[1] - self.target[1]) < 0.02) and (self.tts <= 1e6):
            target_penalty += self.bonus
        if (abs(obs[0] - self.target[0]) < 0.01) and (abs(obs[1] - self.target[1]) < 0.01) and (self.tts > 1e6):
            target_penalty += self.bonus
        torque_penalty = (1 - 0.2 * action[0] ** 2) * (1 - 0.2 * action[1] ** 2)
        velocity_penalty = min(0.8 + 0.2 * np.exp(- 0.2 * (obs[8] ** 2)),
                               0.8 + 0.2 * np.exp(- 0.2 * (obs[9] ** 2)))
        reward = self.step_reward * target_penalty * torque_penalty * velocity_penalty

        # 0105
        # target_penalty =  - 0.5 * ((obs[0] - self.target[0]) ** 2 + (obs[1] - self.target[1]) ** 2)
        # if (abs(obs[0] - self.target[0]) < 0.02) and (abs(obs[1] - self.target[1]) < 0.02):
        #     target_penalty += self.bonus
        # if (abs(obs[0] - self.target[0]) < 0.01) and (abs(obs[1] - self.target[1]) < 0.01):
        #     target_penalty += self.bonus
        # torque_penalty = - 0.05 * (action[0] ** 2 + action[1] ** 2)
        # velocity_penalty = - 0.01 * (obs[8] ** 2 + obs[9] ** 2)
        # reward = self.step_reward * target_penalty * torque_penalty * velocity_penalty
        print(target_penalty, torque_penalty, velocity_penalty, obs[0:3])

        return reward
    
    def cal_isdone(self, obs):
        return super().cal_isdone(obs)
    
    def step(self, action):
        return super().step(action)
    
    def render(self):
        return super().render()
    
    def close(self):
        return super().close()