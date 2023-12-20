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
    def __init__(self, render_mode=None, stable_time=3):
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
        self.trajectory = Trajectory(self.stable_time)
        self.trajectory.set_target(target)
        # get traj of joint angle and end
        _traj = self.trajectory.plan()
        self.stable_step = len(_traj[0])
        self.q_traj = [*_traj[0], *[_traj[0][-1]] * (self.step_max - self.stable_step + 1)]  # ([q,v,a,x,y,theta])
        self.x_traj = [*_traj[3], *[_traj[3][-1]] * (self.step_max - self.stable_step + 1)]
        self.y_traj = [*_traj[4], *[_traj[4][-1]] * (self.step_max - self.stable_step + 1)]
        # print(self.q_traj, self.x_traj, self.y_traj)
    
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
            self.trajectory.set_target(self.target)
            # update traj of joint angle
            # TODO: random + traj
        print(self.trajectory.get_desired_q())

        return obs, {}
    
    def cal_reward(self, obs, action):
        """ Overrides super.cal_reward method.
        """
        # get desired joint angles and positions
        # if self.step_num < self.stable_step:
        #     _q1_d, _q2_d, _q3_d = self.q_traj[self.step_num]
        #     _x_d = self.x_traj[self.step_num]
        #     _y_d = self.y_traj[self.step_num]
        # else:
        #     _q1_d, _q2_d, _q3_d = self.q_traj[-1]
        #     _x_d = self.x_traj[-1]
        #     _y_d = self.y_traj[-1]

        # print('\n', self.step_num)
        # print(*self.q_traj[self.step_num], self.x_traj[self.step_num], self.y_traj[self.step_num])  
        # print((obs[2] - obs[6] - obs[7]), obs[6], obs[7], obs[0], obs[1])

        # calculate reward
        joint_penalty = (0.7 + 0.3 * np.exp(- 50 * (((obs[2] - obs[6] - obs[7]) - self.q_traj[self.step_num][0]) ** 2))) * \
                        (0.7 + 0.3 * np.exp(- 50 * ((obs[6] - self.q_traj[self.step_num][1]) ** 2))) * \
                        (0.7 + 0.3 * np.exp(- 50 * ((obs[7] - self.q_traj[self.step_num][2]) ** 2)))
        target_difference_penalty = (0.7 + 0.3 * np.exp(- 50 * ((obs[0] - self.x_traj[self.step_num]) ** 2))) * \
                                    (0.7 + 0.3 * np.exp(- 50 * ((obs[1] - self.y_traj[self.step_num]) ** 2)))
        torque_penalty = (1 - 0.2 * action[0] ** 2) * (1 - 0.2 * action[1] ** 2)
        velocity_penalty = min(0.8 + 0.2 * np.exp(- 0.1 * (obs[8] ** 2)),
                               0.8 + 0.2 * np.exp(- 0.1 * (obs[9] ** 2)))
        reward = self.step_reward * \
                 joint_penalty * \
                 target_difference_penalty * \
                 torque_penalty * \
                 velocity_penalty
        # print(joint_penalty, target_difference_penalty, torque_penalty, velocity_penalty)
        
        return reward
    
    def cal_isdone(self, obs):
        return super().cal_isdone(obs)
    
    def step(self, action):
        return super().step(action)
    
    def render(self):
        return super().render()
    
    def close(self):
        return super().close()
    
