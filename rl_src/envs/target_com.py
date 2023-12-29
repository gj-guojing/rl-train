# import
import numpy as np
from envs.target import TargetEnv
from utils.cmd import *
from utils.model import TIPModel

class TargetComEnv(TargetEnv):
    """ Inherits TargetEnv class.
    Uses center of mass and inverse kinematics to improve reward function.

    Args:
        TargetEnv (obj): reinforcement learning environment to balanced at target point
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
        super().make(frame_skip, render_mode, target)
        # set model and target
        self.tip_model = TIPModel()
        self.tip_model.set_target(target)
        # calculate desired joint angles
        self.q1_d, self.q2_d, self.q3_d, isclose = self.tip_model.inverse_kinematics()
    
    def set_rand_target(self):
        return super().set_rand_target()
    
    def reset(self, seed=None):
        """ Overrides super.reset method.
        """
        # superclass implement
        obs, info = super().reset(seed)
        # calculate desired joint angles of random target
        if self.isRandTarget:
            self.q1_d, self.q2_d, self.q3_d, isclose = self.tip_model.inverse_kinematics()

        return obs, {}
    
    def cal_reward(self, obs, action):
        """ Overrides super.cal_reward method.
        """

        # 1227
        # joint_penalty = (0.8 + 0.2 * np.exp(- 50 * (((obs[2] - obs[6] - obs[7]) - self.q1_d) ** 2))) * \
        #                 (0.8 + 0.2 * np.exp(- 50 * ((obs[6] - self.q2_d) ** 2))) * \
        #                 (0.8 + 0.2 * np.exp(- 50 * ((obs[7] - self.q3_d) ** 2)))
        # target_difference_penalty = (0.7 + 0.3 * np.exp(- 50 * ((obs[0] - self.target[0]) ** 2))) * \
        #                             (0.7 + 0.3 * np.exp(- 50 * ((obs[1] - self.target[1]) ** 2)))

        xcom = self.tip_model.get_com(obs[2] - obs[6] - obs[7], obs[6], obs[7])[0]
        xcom_penalty = 0.5 + 0.5 * np.exp(- 50 * (xcom ** 2))
        target_penalty = (0.5 + 0.5 * np.exp(- 10 * abs(obs[0] - self.target[0]))) * \
                         (0.5 + 0.5 * np.exp(- 10 * abs(obs[1] - self.target[1])))
        # target_penalty = 0.5 + 0.5 * np.exp(- 10 * ((obs[0] - self.target[0]) ** 2 + (obs[1] - self.target[1]) ** 2)) 
        torque_penalty = (1 - 0.2 * action[0] ** 2) * (1 - 0.2 * action[1] ** 2)
        velocity_penalty = min(0.8 + 0.2 * np.exp(- 0.5 * (obs[8] ** 2)),
                               0.8 + 0.2 * np.exp(- 0.5 * (obs[9] ** 2)))
        reward = self.step_reward * \
                 xcom_penalty * \
                 target_penalty * \
                 torque_penalty * \
                 velocity_penalty
        # print(joint_penalty, target_penalty, torque_penalty, velocity_penalty)
        
        return reward
    
    def cal_isdone(self, obs):
        return super().cal_isdone(obs)
    
    def step(self, action):
        return super().step(action)
    
    def render(self):
        return super().render()
    
    def close(self):
        return super().close()