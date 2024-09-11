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
        self.tip_model = TIPModel(l1=0.325, l2=0.2, l3=0.2)

    def make(self, frame_skip=25, render_mode=False, sim=None):
        # set simulation platform
        self.sim = sim

        if self.sim == "mujoco":
            # load mujoco model and data
            self.model = mujoco.MjModel.from_xml_path("./mj_envs/model/tip.xml")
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
        # render
        self.render_mode = render_mode
        # init pos generator
        self.generator = InitPosGenerator(3,
                                          lower_pos=[-0.08, -0.01, -0.01],
                                          upper_pos=[0.08, 0.01, 0.01], 
                                          step=0.005)
        # domain randomization
        is_random = True
        self.reset_flag = 2 if is_random else 1
        # render
        if render_mode:
            self.render()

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
        # endv = self.tip_model.forward_kinematics_vel(qpos, qvel)
        obs = np.concatenate([qpos, qvel]).astype(np.float32)
        # print(obs)
        return obs
    
    def mj_set_state(self, state):
        self.data.qpos = state
    
    def reset(self, seed=None):
        self.epi += 1
        print("\n---------------episode:", self.epi, "---------------")
        self.time_step = 0
        self.epi_reward = 0
        # set init position
        self.init_pos = self.generator.get_init_pos()
        self.init_pos = [0, 0, 0]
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

        self.obs_last = obs
        return obs, {}
    
    def cal_reward(self, obs, action):
        # TODO: design reward function
        r_jp = np.exp(- 2 * max(obs[0]**2, 
                                obs[1]**2, 
                                obs[2]**2))  # 2
        r_jv = np.exp(- 0.01 * max(obs[3]**2, 
                                   obs[4]**2, 
                                   obs[5]**2))  # 0.01
        torque = 1 - 1 * max(action[0]**2, 
                             action[1]**2)
        reward = 0.5 * r_jp + 0.2 * r_jv + 0.3 * torque
        return reward
    
    def cal_isdone(self, obs):
        isdone = False
        y = 0.325 * np.cos(obs[0]) + 0.2 * np.cos(obs[0] + obs[1]) + 0.2 * np.cos(obs[0] + obs[1] + obs[2])
        
        if (
            (abs(obs[0]) >= np.pi/4) or  
            (y <= 0.2) or
            # (abs(obs[6]) >= 0.4) or              # x offset check 
            # (obs[7] <= 0.2) or                   # y height check
            (self.time_step >= self.max_step)      # max step check
        ):   
            isdone = True
            print(len(self.generator.init_pos))
            self.recorder.record(self.time_step, self.epi_reward)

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
        # time.sleep(self.frame_skip / 1000)
        _action = self.MAX_TORQUE * action

        # add external force
        if True:
            if self.time_step > 200 and self.time_step < (200 + 0.1 / self.frame_skip * 1000):
                self.mj_exf()
            else:
                mujoco.mju_zero(self.data.qfrc_applied)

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
        
        reward = self.cal_reward(obs, action)
        # print(obs, reward)
        isdone = self.cal_isdone(obs)
        self.epi_reward += reward
        self.last_obs = obs

        # render the simulation
        if self.render_mode and self.sim == "mujoco":
            self.viewer.sync()

        return obs, reward, isdone, False, {}

    def render(self):
        # render the simulation
        if self.sim =="mujoco":
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)     
    
    def close(self):
        return
    
    def mj_exf(self):
        mujoco.mj_applyFT(
            self.model,
            self.data,
            [3.6, 0, 0],
            [0, 0, 0],
            self.data.xipos[3],
            3,
            self.data.qfrc_applied,
        )
        print("execute external force")