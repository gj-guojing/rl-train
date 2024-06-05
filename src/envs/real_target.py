# import
import numpy as np
from envs.real import RealEnv
from utils.cmd import cmd, success_callback_new
from utils.model import TIPModel

class RealTargetEnv(RealEnv):
    """ Inherits RealEnv class.
    Defines a reinforcement learning environment to balanced at target point.

    Args:
        RealEnv (obj): basic reinforcement learning environment class
    """      
    def __init__(self, render_mode=None, stable_time=1):
        super().__init__(render_mode)
        self.stable_time = stable_time

    def make(self, frame_skip=25, init=None, render_mode=False, target=None):
        """ Connects with sire and set parameters of dynamics simulation.

        Args:
            frame_skip (int, optional): length of a time step. Defaults to 25.
            render_mode (bool, optional): mode of render. Defaults to False.
            target (list, optional): given target of end. Defaults to None.
        """
        # superclass implement
        super().make(frame_skip, init, render_mode)
        # set target
        if target != None:
            self.target = target
            self.isRandTarget = False
        else:
            self.isRandTarget = True
        # # set bonus
        # self.bonus = 0.1
        # # set model
        # self.tip_model = TIPModel()
        # # total time step 
        # self.tts = 0
        # self.end_traj_generator(_init=[0, 0.725], _target=self.target)

    def set_rand_target(self):
        """ Sets random target if target is not given.
        """
        theta = np.random.uniform(0, 2 * np.pi)
        _x = 0.2 * np.cos(theta)
        _y = 1 + 0.2 * np.sin(theta)
        self.target = [_x, _y]

# obs = [j0p, j1p, j2p, j0v, j1v, j2v, x, y, q, vx, vy, wz, j1f, j2f]
        
    def reset(self, seed=None):
        """ Overrides super.reset method.
        """
        self.time_step = 0
        self.epi_reward = 0
        # msg = [j0p, j1p, j2p, j0v, j1v, j2v], dim=6
        msg = self.rws.sendCmd(cmd(reset=1), success_callback_new)  # reset sire
        # FK to get all state
        # self.x, self.y, self.q = self.tip_model.forward_kinematics(*msg[0:3])
        # _endv = self.tip_model.forward_kinematics_vel(msg[0:3], msg[3:6])
        # self.obs = [*msg, self.x, self.y, self.q, *_endv, 0, 0]  # dim=14
        self.obs = [*msg, 0, 0]  # dim=14
        state = np.array([*self.obs, *self.obs]).astype(np.float32)  # dim=28
        # random target
        if self.isRandTarget:
            self.set_rand_target()
        print(self.target)

        return state, {}

    def end_traj_generator(self, _init, _target):
        # generate linear traj
        self.traj = np.linspace(_init, _target, int(1e3 * self.stable_time/self.frame_skip) + 1)
        self.stable_step = len(self.traj) 

        return self.traj

    def cal_reward(self, obs, action):
        """ Overrides super.cal_reward method.
        """
        # # _index = min(self.time_step, self.stable_step - 1)
        # # update tts
        # self.tts += 1
        target_penalty = 0.2 + 0.8 * np.exp(- 20 * (obs[6] - self.target[0]) ** 2 +
                                            - 20 * (obs[7] - self.target[1]) ** 2) 
        # target_penalty = 0.2 + 0.8 * np.exp(- 20 * (obs[6] - self.traj[_index][0]) ** 2 +
        #                                     - 20 * (obs[7] - self.traj[_index][1]) ** 2) 
        # # precision bonus
        # if (abs(obs[6] - self.target[0]) < 0.02) and (abs(obs[7] - self.target[1]) < 0.02):
        #     target_penalty += self.bonus
        # if (abs(obs[6] - self.target[0]) < 0.01) and (abs(obs[7] - self.target[1]) < 0.01) and (self.tts > 2e6):
        #     target_penalty += self.bonus
        torque_penalty = (1 - 0.2 * action[0] ** 2) * (1 - 0.2 * action[1] ** 2)
        velocity_penalty = min(0.8 + 0.2 * np.exp(- 0.2 * (obs[3] ** 2)),
                               0.8 + 0.2 * np.exp(- 0.2 * (obs[4] ** 2)),
                               0.8 + 0.2 * np.exp(- 0.2 * (obs[5] ** 2)))
        reward = self.step_reward * target_penalty * torque_penalty * velocity_penalty
        print(target_penalty, torque_penalty, velocity_penalty, obs[6:9])

        return reward

    def cal_isdone(self, obs):
        """ Overrides super.cal_isdone method.
        """
        isdone = False
        if (
            (abs(obs[6]) >= 0.6)                   # x offset check
            or (obs[7] <= 0.2)                     # y height check
            # or (abs(obs[2] - 1.5708) >= 1.5708)  # rpy check
            or (self.time_step >= self.step_max)   # max step check
        ):   
            isdone = True
            print('epi_step:', self.time_step, '  epi_reward:', self.epi_reward)

        return isdone    
    
    def step(self, action):
        """ Overrides super.cal_step method.
        """
        # send action and get obs msg from sire
        self.time_step += 1
        action_ = self.torque * action  # real torque
        msg = self.rws.sendCmd(cmd(action_, self.frame_skip, 0), success_callback_new)  # simu with sire
        # FK to get all state
        # self.x, self.y, self.q = self.tip_model.forward_kinematics(*msg[0:3])
        # _endv = self.tip_model.forward_kinematics_vel(msg[0:3], msg[3:6])
        # self.obs_ = [*msg, self.x, self.y, self.q, *_endv, *action]  # new obs, dim=14
        self.obs_ = [*msg, *action]  # dim=14
        state = np.array([*self.obs_, *self.obs]).astype(np.float32)  # dim=28
        reward = self.cal_reward(state, action)
        self.epi_reward += reward
        isdone = self.cal_isdone(state)   
        # update to save obs buffer
        self.obs = self.obs_

        return state, reward, isdone, False, {}
    
    def render(self):
        return super().render()
    
    def close(self):
        return super().close()