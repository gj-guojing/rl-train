# import
import numpy as np
from envs.real import RealEnv
from utils.cmd import *
from utils.model import TIPModel

class RealTargetEnv(RealEnv):
    """ Inherits RealEnv class.
    Defines a reinforcement learning environment to balanced at target point.

    Args:
        RealEnv (obj): basic reinforcement learning environment class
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
        # set model
        self.tip_model = TIPModel()
 
    def set_rand_target(self):
        """ Sets random target if target is not given.
        """
        theta = np.random.uniform(0, 2 * np.pi)
        _x = 0.2 * np.cos(theta)
        _y = 1 + 0.2 * np.sin(theta)
        self.target = [_x, _y]

# obs = [j0p, j1p, j2p, j0v, j1v, j2v, j1f, j2f]
        
    def reset(self, seed=None):
        """ Overrides super.reset method.
        """
        self.time_step = 0
        self.epi_reward = 0
        obs_list = self.rws.sendCmd(cmd(reset=1), success_callback_new)  # reset sire
        obs = np.array([*obs_list, 0, 0]).astype(np.float32)
        # random target
        if self.isRandTarget:
            self.set_rand_target()
        print(self.target)

        return obs, {}

    def cal_reward(self, obs, action):
        """ Overrides super.cal_reward method.
        """
        # target_penalty = 0.2 + 0.8 * np.exp(- 20 * (self.x - self.target[0]) ** 2 +
        #                                     - 20 * (self.y - self.target[1]) ** 2) 
        # if (abs(self.x - self.target[0]) < 0.02) and (abs(self.y - self.target[1]) < 0.02):
        #     target_penalty += self.bonus
        # if (abs(self.x - self.target[0]) < 0.01) and (abs(self.y - self.target[1]) < 0.01):
        #     target_penalty += self.bonus
        # torque_penalty = (1 - 0.2 * action[0] ** 2) * (1 - 0.2 * action[1] ** 2)
        # velocity_penalty = min(0.8 + 0.2 * np.exp(- 0.2 * (obs[4] ** 2)),
        #                        0.8 + 0.2 * np.exp(- 0.2 * (obs[5] ** 2)))
        # reward = self.step_reward * target_penalty * torque_penalty * velocity_penalty
        rpy_penalty = - 0.1 * (self.q - 1.5708)**2    
        height_penalty = - 0.5 * (self.y - 1.2)**2 
        torque_penalty =  - 0.05 * (action[0]**2 + action[1]**2)
        reward = rpy_penalty + height_penalty + torque_penalty + self.step_reward
        
        return reward

    def cal_isdone(self, obs):
        """ Overrides super.cal_isdone method.
        """
        isdone = False
        if (
            (abs(self.x) >= 0.4)                 # x offset check
            or (self.y <= 0.4)                  # y height check
            # or (abs(obs[2] - 1.5708) >= 1.5708)  # rpy check
            or (self.time_step >= self.step_max)  # max step check
        ):   
            isdone = True
            print('epi_step:', self.time_step, '  epi_reward:', self.epi_reward)

        return isdone    
    
    def step(self, action):
        """ Overrides super.cal_isdone method.
        """
        self.time_step += 1
        action_ = self.torque * action  # real torque
        obs_list = self.rws.sendCmd(cmd(action_, self.frame_skip, 0), success_callback_new)  # simu with sire
        obs = np.array([*obs_list, *action]).astype(np.float32)
        # TODO: add last action to the observation list:
        # can significantly improve the efficiency of training
        # WHY?
        self.x, self.y, self.q = self.tip_model.forward_kinematics(*obs[0:3])
        print(self.x, self.y)
        reward = self.cal_reward(obs, action)
        self.epi_reward += reward
        isdone = self.cal_isdone(obs)   

        return obs, reward, isdone, False, {}
    
    def render(self):
        return super().render()
    
    def close(self):
        return super().close()