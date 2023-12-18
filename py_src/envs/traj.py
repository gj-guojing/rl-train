# import
import numpy as np
from envs.target import TargetEnv
from utils.cmd import *
from utils.plan import Trajectory

class TrajectoryEnv(TargetEnv):
    """ Inherits TargetEnv class.
    Uses planned trajectory to improve reward function.

    Args:
        TargetEnv (obj): reinforcement learning environment to balanced at target point
    """
    def __init__(self, render_mode=None, stable_time=2):
        """ Inits parameters of TrajectoryEnv.

        Args:
            render_mode (str, optional): mode of render. Defaults to None.
            stable_time (int, optional): time to reach stable state. Defaults to 2.
        """
        super().__init__(render_mode)
        self.stable_time = stable_time

    def make(self, frame_skip=25, render_mode=False, target=None):
        """ Connects with sire and set parameters of dynamics simulation.

        Args:
            frame_skip (int, optional): length of a time step. Defaults to 25.
            render_mode (bool, optional): mode of render. Defaults to False.
            target (list, optional): given target of end. Defaults to None.
        """
        # superclass implement
        super().make(frame_skip, render_mode, target)
        # set traj and target
        self.traj = Trajectory(self.stable_time)
        self.traj.set_target(target)
        # get traj of joint angle
        self.q_traj = self.traj.plan()[0]  # shape: (len(traj), 3)
        self.stable_step = len(self.q_traj)
    
    def set_rand_target(self):
        return super().set_rand_target()
    
    def reset(self, seed=None):
        """ Overrides super.reset method.
        """
        # superclass implement
        obs, info = super().reset(seed)
        # calculate desired joint angles of random target
        if self.isRandTarget:  
            # self.target has been randomized in super.reset
            self.traj.set_target(self.target)
            # update traj of joint angle
            self.q_traj = self.traj.plan()[0]

        return obs, {}
    
    def cal_reward(self, obs, action):
        """ Overrides super.cal_reward method.
        """
        # getn desired joint angle 
        if self.step_num < self.stable_step:
            q1_d, q2_d, q3_d = self.q_traj[self.step_num]
        else:
            q1_d, q2_d, q3_d = self.q_traj[-1]
        print('\n', self.step_num, q1_d, q2_d, q3_d)  
        # calculate reward
        joint_penalty = (0.8 + 0.2 * np.exp(- 10 * (((obs[2] - obs[6] - obs[7]) - q1_d) ** 2))) * \
                        (0.8 + 0.2 * np.exp(- 10 * ((obs[6] - q2_d) ** 2))) * \
                        (0.8 + 0.2 * np.exp(- 10 * ((obs[7] - q3_d) ** 2)))
        target_difference_penalty = (0.7 + 0.3 * np.exp(- 10 * ((obs[0] - self.target[0]) ** 2))) * \
                                    (0.7 + 0.3 * np.exp(- 10 * ((obs[1] - self.target[1]) ** 2)))
        torque_penalty = (1 - 0.2 * action[0] ** 2) * (1 - 0.2 * action[1] ** 2)
        velocity_penalty = min(0.8 + 0.2 * np.exp(- 0.1 * (obs[8] ** 2)),
                               0.8 + 0.2 * np.exp(- 0.1 * (obs[9] ** 2)))
        reward = self.step_reward * \
                 joint_penalty * \
                 target_difference_penalty * \
                 torque_penalty * \
                 velocity_penalty
        print(joint_penalty, target_difference_penalty, torque_penalty, velocity_penalty)
        
        return reward
    
    def cal_isdone(self, obs):
        return super().cal_isdone(obs)
    
    def step(self, action):
        return super().step(action)
    
    def render(self):
        return super().render()
    
    def close(self):
        return super().close()
    
