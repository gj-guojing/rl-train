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
from utils.cmd import RobotSocket, cmd, cmd_3a, success_callback_new, success_callback_3a
from utils.function import exp_neg_L1, exp_neg_L2, neg_quad
from utils.controller import *
from utils.momentum import *

class TipEnv(gym.Env):
    def __init__(self):
        #* open mujoco viewer directly:
        #* $ python -m mujoco.viewer --mjcf=./mj_envs/model/tip.xml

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
        self.tip_model = TIPModel(l1=0.2, l2=0.2, l3=0.2)
        # external force index
        self.exf_index = 3
        # cmd function
        self.cmd_func = cmd
        self.callback = success_callback_new
        # xml path
        self.xml_path = "./mj_envs/model/tip_ms.xml"
        # momentum
        self.momentum = Momentum()
        self.filter_length = 1

    def make(self, frame_skip=25, render_mode=False, sim=None, ct='T'):
        # set simulation platform
        self.sim = sim

        if self.sim == "mujoco":
            self.model = mujoco.MjModel.from_xml_path(self.xml_path)
            self.data = mujoco.MjData(self.model)
            print("mujoco model loaded")
        elif self.sim == "sire":
            # websocket connect
            self.websocket = ws.WebSocket()
            try:
                self.websocket.connect("ws://127.0.0.1:5868")
            except:
                if os.name == "nt":
                    print("windows")
                    os.system("start mj_envs\start_sire.bat")
                elif os.name =="posix":
                    print("unix")
                    os.system("bash mj_envs/start_sire.sh")
                self.websocket.connect("ws://127.0.0.1:5868")
            self.rws = RobotSocket(self.websocket)
            print("sire websocket connected")

        # set frame skip and step
        self.frame_skip = frame_skip
        self.max_step = int(1000 * self.TOTAL_TIME / self.frame_skip)
        self.dt = frame_skip / 1000
        # q difference
        self.q_diff = np.array([0.0, 0.0, 0.0])
        self.end_diff = np.array([0.0, 0.0])
        # render
        self.render_mode = render_mode
        # init pos generator
        self.generator = InitPosGenerator(3,
                                          lower_pos=[-0.05, -0.01, -0.01],
                                          upper_pos=[0.05, 0.01, 0.01], 
                                          step=0.01)
        # render
        if render_mode:
            self.render()
        # domain randomization
        is_random = not True
        self.reset_flag = 2 if is_random else 1
        # sensor noise
        self.is_noise = not True
        self.noise_scale_q = 0.001
        self.noise_scale_v = 0.005
        # cur
        self.is_cur = True
        self.stage = 0 if self.is_cur else 3
        self.MAX_STAGE = 10
        # control type
        self.control_type = ct  # P: position, T: torque

#* obs = [j0p, j1p, j2p, j0v, j1v, j2v, x, y, q, vx, vy, wz, j1f, j2f]

    def mj_get_state(self):
        # get the current state of the robot
        """
        data.qpos: joint position (3d)
        data.qvel: joint velocity (3d)
        data.qacc: joint acceleration (3d)
        data.actuator_force: joint torque(2d)
        """
        qpos = self.data.qpos
        qvel = self.data.qvel
        qacc = self.data.qacc  
        qfrc = self.data.actuator_force
        # end = self.tip_model.forward_kinematics(*qpos)
        # print(end)
        # endv = self.tip_model.forward_kinematics_vel(qpos, qvel)
        result = np.concatenate([qpos, qvel, qacc]).astype(np.float32)
        # print(obs)
        return result
    
    def mj_set_state(self, state):
        # print(self.data.qpos, state)
        self.data.qpos = state
    
    def mj_exfrc(self, exfrc, t_start, t_end):
        if self.time_step > (t_start / self.frame_skip * 1000) and self.time_step < ((t_end / self.frame_skip * 1000) + 1):
            self.data.xfrc_applied[self.exf_index] = [exfrc, 0, 0, 0, 0, 0]
            print("execute external force =", exfrc, ", time =", self.time_step * self.frame_skip / 1000)
        else:
            self.data.xfrc_applied[self.exf_index] = [0, 0, 0, 0, 0, 0]
            print("execute external force =", exfrc, ", time =", self.time_step * self.frame_skip / 1000)

    def mj_rdexf(self, exf_max):
        _rdexf = np.random.uniform(-exf_max, exf_max)
        self.data.xfrc_applied[self.exf_index] = [_rdexf, 0, 0, 0, 0, 0]
        print("execute external force =", _rdexf, ", time =", self.time_step * self.frame_skip / 1000)

    def reset(self, seed=None):
        # q difference
        self.q_diff = np.array([0.0, 0.0, 0.0])
        # episode
        self.epi += 1
        print("\n---------------episode:", self.epi, "---------------")
        self.time_step = 0
        self.epi_reward = 0

        # set init position
        # self.init_pos = self.generator.get_init_pos()

        # curriculum
        if self.stage >= 0:
            # self.init_pos = [np.random.uniform(-0.01 * self.stage, 0.01 * self.stage), 
            #                  np.random.uniform(-0.01, 0.01), 
            #                  np.random.uniform(-0.01, 0.01)]             
            self.init_pos = [np.random.choice([-1, 1]) * 0.01 * self.stage, 
                             np.random.uniform(-0.01, 0.01), 
                             np.random.uniform(-0.01, 0.01)] 
            # self.init_pos = [ -0.2811797611877947 , 0.9913703108581091 , -1.3846676410358945]
            self.init_pos = [0.1, 0, 0]
            # self.filter_length = 10  
        if self.stage >= 2:
            self.reset_flag = 2
            # self.filter_length = 2
        if self.stage >= 3:  
            self.is_noise = not True
            self.noise_scale_q = 0.004 * self.stage / self.MAX_STAGE
            self.noise_scale_v = 0.02 * self.stage / self.MAX_STAGE
            print("with noise!")
            # self.filter_length = 3
        if self.stage == self.MAX_STAGE + 1:
            self.init_pos = [np.random.uniform(-0.1 * self.stage / self.MAX_STAGE,
                                                0.1 * self.stage / self.MAX_STAGE), 
                             np.random.uniform(-0.01, 0.01), 
                             np.random.uniform(-0.01, 0.01)] 

        print("filter length:", self.filter_length)
        print("stage:", self.stage, "init_pos:", self.init_pos)

        if self.sim == "mujoco":
            # reset the simulation
            mujoco.mj_resetData(self.model, self.data) 
            self.mj_set_state(self.init_pos)
            # self.data.qvel[0] = 0.464
            # get initial observation
            obs = self.mj_get_state()[:6]
        elif self.sim == "sire":
            obs = np.array(self.rws.sendCmd(self.cmd_func(step=0, 
                                                          reset=self.reset_flag, 
                                                          position=self.init_pos, 
                                                          random_coefficient=0.05),  # 1% random
                                            self.callback)[0:6]).astype(np.float32)  # reset sire
            if self.reset_flag == 2:
                print("with random dynamics!")
            if self.callback == success_callback_new:
                obs[0] -= np.pi/2

        # last buffer
        self.last_acc = [0, 0, 0]
        self.last_action = [0, 0]
        self.last_obs = obs
        return obs, {}
    
    def cal_reward(self, obs, action):
        # _des = [ 0.5022722,  -1.3681793,   0.64436428] # 0.1_0.5
        # _des = [ -0.10735856442057065 , 0.5313432023222141 , -1.358385383303044] # 0.1_0.5   ******************
        # _des = [ 0.19763697206874975 , -0.29238360418927445 , -0.9245656901688964] # 0.15_0.5   ******************
        # _des = [ 0.044666205164922, 0.06438558917748682, -0.8212340160972101] # 0.1_0.55   ******************
        # _des = [ -0.2811797611877947 , 0.9913703108581091 , -1.3846676410358945] # 0.05_0.5   ******************
        _des = [ -0.19449629954644848 , 0.8169628840863267 , -1.7193043621436175] # 0.1_0.45   ******************

        # _des = [ 0.63218565, -2.002193887179586, 1.25877932]  # 0.1_0.4
        # _des = [ -0.2547026243814422 , 1.0301090404249298 , -2.0224515161675978]  # 0.1_0.4 
        # _des = [ 0.45338654, -0.9510126,  -1.35455597] # 0.2_0.3
        # _des = [ 0.43002965, -0.88035365, -0.92855591] # 0.2_0.4
        # _des = [ 0.30313721, -0.76180929, -0.46075036] # 0.2_0.5
        # _des = [-0.5022722,  1.3681793,   -0.64436428] # -0.1_0.5
        # _des = [ -0.43002965, 0.88035365, 0.92855591] # -0.2_0.4
        # _des = [ 0.58835449, -1.37855506, -1.34576397] # 0.2_0.2
        # _des = [-0.25470262,  1.03010904,  4.26073379-np.pi*2]  # 0.2_0.2
        # _des = [0, 0, 0]
        end = np.array(self.tip_model.forward_kinematics(*obs[:3])[:2])
        _des_end = [0.1, 0.45]
        L, dL = self.momentum.get_L_and_dL(obs)
        # print(end, L, dL)
        # _des = [0, 0, 0]
        threshold = 1.5
        if self.time_step * self.dt > threshold:
            self.q_diff += np.abs(obs[:3] - _des)
            # self.end_diff += np.abs(end - _des_end)
        # print("total q_diff:", self.q_diff)
        dist = "L1"
        if dist == "L1":
            if self.time_step * self.dt > threshold:
                r_end = exp_neg_L1(real=end, des=_des_end, coef=20)
                r_jp = exp_neg_L1(real=obs[:3], des=_des, coef=4)
                r_jv = exp_neg_L1(real=obs[-3:], des=[0,0,0], coef=0.2)
            else:
                r_end = exp_neg_L1(real=end, des=_des_end, coef=5)
                r_jp = exp_neg_L1(real=obs[:3], des=_des, coef=1)
                r_jv = exp_neg_L1(real=obs[-3:], des=[0,0,0], coef=0.2)
            # r_jp = exp_neg_L1(real=[*obs[:2], 5 * obs[2]], des=_des, coef=1)
            # r_jv = exp_neg_L1(real=[*obs[3:5], 10 * obs[5]], des=[0,0,0], coef=0.2)
            # r_jp = exp_neg_L1(real=[5 * obs[0], *obs[1:3]], des=_des, coef=1)
            # r_jv = exp_neg_L1(real=[10 * obs[3], *obs[4:6],], des=[0,0,0], coef=0.2)
            r_ja = exp_neg_L1(real=obs[-3:] / self.dt, des=self.last_obs[-3:] / self.dt, coef=0.04)
        elif dist == "L2":
            r_jp = exp_neg_L2(real=obs[:3], des=_des, coef=1)
            r_jv = exp_neg_L2(real=obs[-3:], des=[0,0,0], coef=0.04)
            r_ja = exp_neg_L2(real=obs[-3:] / self.dt, des=self.last_obs[-3:] / self.dt, coef=0.0016)         
        r_torque = max(1 + neg_quad(real=action, des=[0,0], coef=0.005), 0)
        r_smooth = max(1 + neg_quad(real=action, des=self.last_action, coef=0.005), 0)

        # integral reward
        r_integral = neg_quad(real=self.q_diff, des=[0,0,0], coef=0.0002)
        # r_integral = neg_quad(real=[*self.q_diff[0:2], 3 * self.q_diff[2]], des=[0,0,0], coef=0.0002)
        # r_integral = neg_quad(real=[2 * self.q_diff[0], *self.q_diff[1:3]], des=[0,0,0], coef=0.0002)
        # print(r_integral)    
        # r_integral = neg_quad(real=self.end_diff, des=[0,0], coef=0.0002)
        r_integral = 0

        # lqr teacher
        # action_lqr = utpr_lqr(obs)
        # r_lqr = exp_neg_L2(real=action, des=action_lqr, coef=10)

        # momentum reward
        r_L = exp_neg_L2(real=L, des=0, coef=100)
        r_dL = exp_neg_L2(real=dL, des=0, coef=10)
        r_momentum = 0.5 * (r_L + r_dL)
        # print(L, dL)
        # print()

        reward = max(0.3 * r_jp + 0.3 * r_end + 0.2 * r_jv + 0 * r_momentum + 0.1 * r_torque + 0.1 * r_smooth + r_integral, 0.1)
        # reward = max(0.4 * r_jp + 0.1 * r_jv + 0.1 * r_ja + 0.2 * r_torque + 0.1 * r_smooth + 0.1 * r_momentum + r_integral, 0.2)
        # reward = max(0.4 * r_jp + 0.2 * r_torque + 0.2 * r_smooth + 0.2 * r_momentum + r_integral, 0.1)

        # print(r_jp, r_end, r_jv, r_torque, r_smooth, r_integral)
        # print("lqr: ", r_lqr, "rl: ", r_rl, "r: ", reward)

        if (
            (abs(obs[1]) >= 1.9) or  
            (abs(obs[2]) >= 1.9)
        ):
            reward = -1

        return reward
    
    def cal_isdone(self, obs):
        isdone = False
        y = 0.2 * np.cos(obs[0]) + 0.2 * np.cos(obs[0] + obs[1]) + 0.2 * np.cos(obs[0] + obs[1] + obs[2])
        
        if (
            (abs(obs[0]) >= np.pi/4) or  
            (y <= 0.01) or
            (abs(obs[1]) >= 2.1) or  
            (abs(obs[2]) >= 2.1) or  
            # (abs(obs[6]) >= 0.4) or              # x offset check 
            # (obs[7] <= 0.2) or                   # y height check
            (self.time_step >= self.max_step)      # max step check
        ):   
            isdone = True
            # print(len(self.generator.init_pos))
            self.recorder.record(self.time_step, self.epi_reward, self.TOTAL_TIME / self.dt)

            # # curriculum learning stage change
            # if self.recorder.cnt >= 10 and self.stage <= self.MAX_STAGE:
            #     self.recorder.cnt = 0
            #     self.stage += 1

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
        self.time_step += 1

        if self.control_type == 'T':
            _action = self.MAX_TORQUE * action
        elif self.control_type == 'P':
            # print('nn output: ', action)
            _action = clamp(pd_controller(action, self.last_obs[1:3], self.last_obs[4:6], 10, 1.5), self.MAX_TORQUE)
            # print('pd output: ', _action)

        if self.sim == "mujoco":
            # add external force
            # self.mj_exfrc(exfrc=-4, t_start=5, t_end=5.1)
            # self.mj_exfrc(exfrc=-5, t_start=8, t_end=8.1)
            # self.mj_rdexf(exf_max=3)
            # print("qfrc", self.data.qfrc_applied)
            # print("xfrc", self.data.xfrc_applied) 

            # multi-step
            self.multi_mj_step(_action, self.frame_skip)
            # get observation
            obs = self.mj_get_state()
        elif self.sim == "sire":
            obs = np.array(self.rws.sendCmd(self.cmd_func(action=_action, 
                                                          step=self.frame_skip), 
                                            self.callback)[0:6]).astype(np.float32)  # simu with sire
            obs[0] -= np.pi/2

        # sensor noise
        if self.is_noise:
            noise_q = np.random.uniform(-self.noise_scale_q, self.noise_scale_q, 3)
            noise_v = np.random.uniform(-self.noise_scale_v, self.noise_scale_v, 3)
            noise = [*noise_q, *noise_v]
            print("add noise =", noise)
            obs += noise

        reward = self.cal_reward(obs, _action)
        self.epi_reward += reward

        # buffer
        self.last_acc = (obs[3:6] - self.last_obs[3:6]) / self.dt
        self.last_action = _action
        self.last_obs = obs

        # render the simulation
        if self.render_mode and self.sim == "mujoco":
            self.viewer.sync()

        isdone = self.cal_isdone(obs)
        
        return obs, reward, isdone, False, {}

    def render(self):
        # render the simulation
        if self.sim =="mujoco":
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)   
            self.viewer.cam.lookat = [0, 0, 0.35]
            self.viewer.cam.distance = 1.5  # 设置相机与目标的距离
            self.viewer.cam.azimuth = -90   # 设置相机绕z轴旋转的角度
            self.viewer.cam.elevation = 0   # 设置相机绕x轴旋转的角度  
    
    def close(self):
        return
