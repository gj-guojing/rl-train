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
            self.x_target, self.y_target = target[0], target[1]
            self.isRandTarget = False
        else:
            self.isRandTarget = True

    def set_rand_target(self):
        """ Sets random target if target is not given.
        """
        theta = np.random.uniform(0, 2 * np.pi)
        self.x_target = 0.2 * np.cos(theta)
        self.y_target = 1 + 0.2 * np.sin(theta)

    def reset(self, seed=None):
        """ Overrides super.reset method.
        """
        self.step_num = 0
        self.epi_reward = 0
        obs = np.array(self.rws.sendCmd(cmd(reset=1), success_callback))\
            .astype(np.float32) # reset sire
        obs[10:12] = [0, 0]
        # random target
        if self.isRandTarget:
            self.set_rand_target()
        print([self.x_target, self.y_target])

        return obs, {}

    def cal_reward(self, obs, action):
        """ Overrides super.cal_reward method.
        """
        # target_difference_penalty = - 0.5 * ((obs[0] - self.x_target)**2 + \
        #                                       2*(obs[1] - self.y_target)**2) 
        # torque_penalty =  - 0.05 * (action[0]**2 + action[1]**2)
        # reward = target_difference_penalty + torque_penalty + self.step_reward
        target_difference_penalty = np.exp(- 50 * ((obs[0] - self.x_target) ** 2)) * \
                                    np.exp(- 50 * ((obs[1] - self.y_target) ** 2))
        torque_penalty = (1 - 0.2 * action[0] ** 2) * (1 - 0.2 * action[1] ** 2)
        velocity_penalty = min(0.5 + 0.5 * np.exp(- 0.1 * (obs[8] ** 2)),
                               0.5 + 0.5 * np.exp(- 0.1 * (obs[9] ** 2)))
        reward = self.step_reward * target_difference_penalty *  torque_penalty * velocity_penalty
        # print(target_difference_penalty, torque_penalty, velocity_penalty)

        return reward
    
    def cal_isdone(self, obs):
        return super().cal_isdone(obs)
    
    def step(self, action):
        return super().step(action)
    
    def render(self):
        return super().render()
    
    def close(self):
        return super().close()