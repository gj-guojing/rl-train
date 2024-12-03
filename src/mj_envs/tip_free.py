#import
import mujoco
import gymnasium as gym
import mujoco.viewer
import numpy as np
import os
import time
import websocket as ws
from utils.model import TIPModel
from utils.generator import InitPosGenerator
from utils.recorder import Recorder
from utils.cmd import RobotSocket, cmd, success_callback_new
from utils.function import exp_neg_L1, exp_neg_L2, neg_quad

class TipFreeEnv(gym.Env):
    def __init__(self):
        #* open mujoco viewer directly:
        #* $ python -m mujoco.viewer --mjcf=./mj_envs/model/tip_free.xml

        # epi saver
        self.epi = 0
        self.recorder = Recorder()
        # dims and spaces
        self.action_space_dim = 2
        self.observation_space_dim = 6
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(self.action_space_dim, ), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.observation_space_dim, ), dtype=np.float32)
        # constants
        self.MAX_TORQUE = 10
        self.TOTAL_TIME = 10
        self.WEIGHT = np.array([0, 0, 0.4, 0.2, 0.2, 0.1, 0.1])
        # tip model
        self.tip_model = TIPModel(l1=0.325, l2=0.2, l3=0.2)
        # external force index
        self.exf_index = 4
        # action buffer
        self.last_action = [0, 0]

    def make(self, frame_skip=25, render_mode=False, sim=None):
        # set simulation platform
        self.sim = sim

        # load mujoco model and data
        self.model = mujoco.MjModel.from_xml_path("./mj_envs/model/tip_free.xml")
        self.data = mujoco.MjData(self.model)
        print("mujoco model loaded")

        # set frame skip and step
        self.frame_skip = frame_skip
        self.max_step = int(1000 * self.TOTAL_TIME / self.frame_skip)
        self.dt = frame_skip / 1000
        # render
        self.render_mode = render_mode
        # init pos generator
        self.generator = InitPosGenerator(3,
                                          lower_pos=[-0.02, -0.01, -0.01],
                                          upper_pos=[0.02, 0.01, 0.01], 
                                          step=0.005)
        # domain randomization
        is_random = True
        self.reset_flag = 2 if is_random else 1
        # sensor noise
        self.is_noise = True
        self.noise_scale_q = 0.001
        self.noise_scale_v = 0.005
        # render
        if render_mode:
            self.render()

        # default sim: mujoco
        self.sim = "mujoco"
        # cur
        self.is_cur = True
        self.stage = 1 if self.is_cur else 3

#* obs = [j0p, j1p, j2p, j0v, j1v, j2v, x, y, q, vx, vy, wz, j1f, j2f]

    def mj_get_state(self):
        # get the current state of the robot
        """
        data.qpos: joint position (3d)
        data.qvel: joint velocity (3d)
        data.qacc: joint acceleration (3d)
        data.actuator_force: joint torque(2d)
        """
        # print(self.data.qpos)
        # print(self.data.qvel)
        #* freejoint
        qpos = [self.data.qpos[5], *self.data.qpos[7:]]
        qvel = [self.data.qvel[4], *self.data.qvel[6:]]
        qacc = self.data.qacc
        qfrc = self.data.actuator_force
        # end = self.tip_model.forward_kinematics(*qpos)
        # endv = self.tip_model.forward_kinematics_vel(qpos, qvel)
        obs = np.concatenate([qpos, qvel]).astype(np.float32)
        # print(obs)
        return obs
    
    def mj_set_state(self, state):
        self.data.qpos[5] = state[0]
        self.data.qpos[7:] = state[1:]
        self.data.qvel[4] = 0
        self.data.qvel[6:] = [0, 0]
    
    def reset(self, seed=None):
        # q difference
        self.q_diff = np.array([0.0, 0.0, 0.0])
        # episode
        self.epi += 1
        print("\n---------------episode:", self.epi, "---------------")
        self.time_step = 0
        self.epi_reward = 0
        # set init position
        self.init_pos = self.generator.get_init_pos()

        # cur stage
        if self.stage == 1:
            print("stage: 1")
            self.init_pos = [0.014, 0.0, 0.0]
            # self.init_pos = [np.random.uniform(-0.05, 0.05), np.random.uniform(-0.01, 0.01), np.random.uniform(-0.01, 0.01)]
        elif self.stage >= 2:
            self.init_pos = [np.random.uniform(-0.02, 0.02), np.random.uniform(-0.01, 0.01), np.random.uniform(-0.01, 0.01)]
        # self.init_pos = [0, 0, 0] 
        print("init_pos:", self.init_pos)

        if self.sim == "mujoco":
            # reset the simulation
            mujoco.mj_resetData(self.model, self.data) 
            self.mj_set_state(self.init_pos)
            # get initial observation
            obs = self.mj_get_state()
        elif self.sim == "sire":
            obs = np.array(self.rws.sendCmd(cmd(step=self.frame_skip, 
                                                reset=self.reset_flag, 
                                                position=self.init_pos, 
                                                random_coefficient=0.1), 
                                            success_callback_new)[0:6]).astype(np.float32)  # reset sire
            obs[0] -= np.pi/2

        self.last_obs = obs
        return obs, {}
    
    # def cal_reward(self, obs, action):
    #     # TODO: design reward function
    #     # print(self.data.qpos[2])
    #     if (self.data.qpos[2] >= 0.01):
    #         print("fly!")
    #         return 0
    #     r_jp = np.exp(- 2 * max(obs[0]**2, 
    #                             obs[1]**2, 
    #                             obs[2]**2))  # 2
    #     r_jv = np.exp(- 0.01 * max(obs[3]**2, 
    #                                obs[4]**2, 
    #                                obs[5]**2))  # 0.01
    #     torque = 1 - 1 * max(action[0]**2, 
    #                          action[1]**2)
    #     reward = 0.5 * r_jp + 0.2 * r_jv + 0.3 * torque
    #     return reward
    def cal_reward(self, obs, action):
        # print(self.data.qpos[2])
        if (self.data.qpos[2] >= 0.01):
            print("fly!")
            return 0
        _des = [0, 0, 0]
        threshold = 2
        if self.time_step * self.dt > threshold:
            self.q_diff += np.abs(obs[:3] - _des)
        # print("total q_diff:", self.q_diff)
        dist = "L1"
        if dist == "L1":
            r_jp = exp_neg_L1(real=obs[:3], des=_des, coef=1)
            r_jv = exp_neg_L1(real=obs[-3:], des=[0,0,0], coef=0.2)
            r_ja = exp_neg_L1(real=obs[-3:] / self.dt, des=self.last_obs[-3:] / self.dt, coef=0.04)
        elif dist == "L2":
            r_jp = exp_neg_L2(real=obs[:3], des=_des, coef=1)
            r_jv = exp_neg_L2(real=obs[-3:], des=[0,0,0], coef=0.04)
            r_ja = exp_neg_L2(real=obs[-3:] / self.dt, des=self.last_obs[-3:] / self.dt, coef=0.0016)              
        r_torque = 1 + neg_quad(real=action, des=[0,0], coef=0.5)
        r_smooth = 1 + neg_quad(real=action, des=self.last_action, coef=0.5)
        # print(r_jp, r_jv, r_ja, r_torque, r_smooth)
        # r_jp = np.exp(- 1 * (obs[0]**2 + 
        #                      obs[1]**2 +
        #                      obs[2]**2))  # 2
        # r_jv = np.exp(- 0.01 * (obs[3]**2 +
        #                         obs[4]**2 +
        #                         obs[5]**2))  # 0.01
        # r_ja = np.exp(- 0.0001 * (((obs[3] - self.last_obs[3]) / self.dt)**2 +
        #                           ((obs[4] - self.last_obs[4]) / self.dt)**2 +
        #                           ((obs[5] - self.last_obs[5]) / self.dt)**2))  # 0.0001
        # r_torque = 1 - 0.5 * (action[0]**2 + 
        #                       action[1]**2)
        # r_smooth = 1 - 0.5 * ((action[0] - self.last_action[0])**2 + 
        #                       (action[1] - self.last_action[1])**2)
        r_integral = neg_quad(real=self.q_diff, des=[0,0,0], coef=0.0002)
        # r_integral = 0
        reward = max(0.4 * r_jp + 0.2 * r_jv + 0.1 * r_ja + 0.2 * r_torque + 0.1 * r_smooth + r_integral, 0.1)
        print(obs, action)
        print(r_jp, r_jv, r_ja, r_torque, r_smooth, r_integral)
        # print(reward)
        return reward
    
    def cal_isdone(self, obs):
        isdone = False
        y = 0.325 * np.cos(obs[0]) + 0.2 * np.cos(obs[0] + obs[1]) + 0.2 * np.cos(obs[0] + obs[1] + obs[2])
        
        if (
            # (abs(obs[0]) >= np.pi/4) or  
            # (y <= 0.2) or
            # (abs(obs[6]) >= 0.4) or              # x offset check 
            # (obs[7] <= 0.2) or                   # y height check
            (self.time_step >= self.max_step)    # max step check
            # (self.data.qpos[2] >= 0.01)            # 离地检测
        ):   
            isdone = True 
            print("remain init pos:", len(self.generator.init_pos))
            self.recorder.record(self.time_step, self.epi_reward)
            # curriculum learning stage change
            if self.recorder.cnt >= 10 and self.stage < 3:
                self.recorder.cnt = 0
                self.stage += 1

        # del init pos if reach max step
        if self.time_step >= self.max_step:
            self.generator.del_init_pos(self.init_pos)

        return isdone
    
    def multi_mj_step(self, action, step):      
        for i in range(step):
            # set torque
            self.data.ctrl[:] = action
            # step simulation
            mujoco.mj_step(self.model, self.data)
    
    def step(self, action):
        # time.sleep(self.frame_skip / 1000)
        self.time_step += 1
        _action = self.MAX_TORQUE * action

        # add external force
        self.mj_exfrc(exfrc=-2.5, t_start=5, t_end=5.1)
        # print("qfrc", self.data.qfrc_applied)
        # print("xfrc", self.data.xfrc_applied)
        
        if self.sim == "mujoco":
            # multi-step
            self.multi_mj_step(_action, self.frame_skip)
            # get observation
            obs = self.mj_get_state()
        elif self.sim == "sire":
            obs = np.array(self.rws.sendCmd(cmd(action=_action, 
                                                step=self.frame_skip), 
                                            success_callback_new)[0:6]).astype(np.float32)  # simu with sire
            obs[0] -= np.pi/2

        # sensor noise
        if self.is_noise:
            noise_q = np.random.uniform(-self.noise_scale_q, self.noise_scale_q, 3)
            noise_v = np.random.uniform(-self.noise_scale_v, self.noise_scale_v, 3)
            noise = [*noise_q, *noise_v]
            # print("add noise =", noise)
            obs += noise

        reward = self.cal_reward(obs, action)
        # print(obs, reward)
        isdone = self.cal_isdone(obs)
        self.epi_reward += reward
        self.last_obs = obs
        self.last_action = action

        # render the simulation
        if self.render_mode:
            self.viewer.sync()

        return obs, reward, isdone, False, {}

    def render(self):
        # render the simulation
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)     
        self.viewer.cam.lookat = [0, 0, 0.35]
        self.viewer.cam.distance = 1.5  # 设置相机与目标的距离
        self.viewer.cam.azimuth = -90  # 设置相机绕z轴旋转的角度
        self.viewer.cam.elevation = 0  # 设置相机绕x轴旋转的角度  
    
    def close(self):
        return 

    def mj_exfrc(self, exfrc, t_start, t_end):
        if self.time_step > (t_start / self.frame_skip * 1000) and self.time_step < ((t_end / self.frame_skip * 1000) + 1):
            # mujoco.mj_applyFT(
            #     self.model,
            #     self.data,
            #     [exfrc, 0, 0],
            #     [0, 0, 0],
            #     self.data.xipos[self.exf_index],
            #     self.exf_index,
            #     self.data.xfrc_applied,
            # )
            self.data.xfrc_applied[self.exf_index] = [exfrc, 0, 0, 0, 0, 0]            
            print("execute external force =", exfrc, ", time =", time)
        else:
            mujoco.mju_zero(self.data.qfrc_applied)