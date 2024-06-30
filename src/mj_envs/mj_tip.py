import mujoco
import gymnasium as gym
import mujoco.viewer
import numpy as np
import time
from utils.model import TIPModel
from utils.generator import InitPosGenerator
from utils.recorder import Recorder

class MjTipEnv(gym.Env):
    def __init__(self):
        #* open mujoco viewer directly:
        #* $ python -m mujoco.viewer --mjcf=./mj_envs/model/tip.xml

        # epi saver
        self.epi = 0
        self.recorder = Recorder()
        # load mujoco model and data
        self.model = mujoco.MjModel.from_xml_path("./mj_envs/model/tip.xml")
        self.data = mujoco.MjData(self.model)
        # dims
        self.action_space_dim = 2
        self.observation_space_dim = 6
        # spaces
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(self.action_space_dim, ), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.observation_space_dim, ), dtype=np.float32)
        # constants
        self.MAX_TORQUE = 10
        self.TOTAL_TIME = 10
        # tip model
        self.tip_model = TIPModel(l1=0.325, l2=0.2, l3=0.2)
        self.WEIGHT = np.array([0, 0, 0.4, 0.2, 0.2, 0.1, 0.1])

    def make(self, frame_skip=25, render_mode=False):
        # set frame skip and step
        self.frame_skip = frame_skip
        self.max_step = int(1000 * self.TOTAL_TIME / self.frame_skip)
        self.dt = frame_skip / 1000
        # render
        self.render_mode = render_mode
        # init pos generator
        self.generator = InitPosGenerator(dim=3, 
                                          lower_pos=[-0.1, -0.05, -0.05], 
                                          upper_pos=[0.1, 0.05, 0.05], 
                                          step=0.01)
        if render_mode:
            self.render()

#* obs = [j0p, j1p, j2p, j0v, j1v, j2v, x, y, q, vx, vy, wz, j1f, j2f]

    def get_state(self):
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
    
    def set_state(self, state):
        self.data.qpos = state
    
    def reset(self, seed=None):
        self.epi += 1
        print("\n---------------episode:", self.epi, "---------------")
        self.time_step = 0
        self.epi_reward = 0
        # reset the simulation
        mujoco.mj_resetData(self.model, self.data) 
        # _position = [-0.1, 0.2, 0]
        # _position = [np.random.uniform(-0.15, 0.15), np.random.uniform(-0.01, 0.01), np.random.uniform(-0.01, 0.01)]
        # print(_position)
        self.init_pos = self.generator.get_init_pos()
        print("init_pos:", self.init_pos)
        self.set_state(self.init_pos)
        # get initial observation
        obs = self.get_state()
        # save last obs
        self.obs_last = obs
        return obs, {}
    
    def cal_reward(self, obs, action):
        # TODO: design reward function
        # r_ep = np.exp(- 5 * ((obs[6] - 0)**2 + (obs[7] - 0.725)**2))
        # r_ev = np.exp(- 0.2 * max(obs[9]**2, obs[10]**2)) 
        r_jp = np.exp(- 2 * max(obs[0]**2, 
                                obs[1]**2, 
                                obs[2]**2))     # 2
        r_jv = np.exp(- 0.01 * max(obs[3]**2, 
                                   obs[4]**2, 
                                   obs[5]**2))  # 0.01
        # r_ja = np.exp(- 0.00001 * max(((obs[4] - self.obs_last[4]) / self.dt)**2, ((obs[5] - self.obs_last[5]) / self.dt)**2))  
        torque = 1 - 1 * max(action[0]**2, 
                             action[1]**2)
        # torque_smooth = 1 - 1 * max((action[0] - self.obs_last[12])**2, (action[1] - self.obs_last[13])**2)

        # term = np.array([r_ep, r_ev, r_jp, r_jv, r_ja, torque, torque_smooth])
        # reward = np.dot(self.WEIGHT, term)
        reward = 0.5 * r_jp + 0.3 * r_jv + 0.2 * torque
        return reward
    
    def cal_isdone(self, obs):
        isdone = False
        y = 0.325 * np.cos(obs[0]) + 0.2 * np.cos(obs[0] + obs[1]) + 0.2 * np.cos(obs[0] + obs[1] + obs[2])
        
        if (
            (abs(obs[0]) >= np.pi/4) or  
            (y <= 0.2) or
            # (abs(obs[6]) >= 0.4) or              # x offset check 
            # (obs[7] <= 0.2) or                   # y height check
            (self.time_step >= self.max_step)    # max step check
        ):   
            isdone = True
            self.recorder.record(self.time_step, self.epi_reward)
            # episode information
            print('epi_len:', self.time_step, 
                  ', epi_reward:', self.epi_reward)

        # del init pos if reach max step
        if self.time_step >= self.max_step:
            self.generator.del_init_pos(self.init_pos)
            print(self.init_pos, "is deleted!")

        return isdone
    
    def multi_mj_step(self, action, step):
        for i in range(step):
            # set torque
            self.data.ctrl[:] = self.MAX_TORQUE * action
            # step simulation
            mujoco.mj_step(self.model, self.data)
    
    def step(self, action):
        self.time_step += 1
        # time.sleep(self.frame_skip / 1000)
        
        # multi-step
        self.multi_mj_step(action, self.frame_skip)

        # get observation
        obs = self.get_state()
        # calculate reward
        reward = self.cal_reward(obs, action)
        # print(obs, reward)
        self.epi_reward += reward
        isdone = self.cal_isdone(obs)
        # save last obs
        self.last_obs = obs
        # render the simulation
        if self.render_mode:
            self.viewer.sync()

        return obs, reward, isdone, False, {}

    def render(self):
        # render the simulation
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)     
    
    def close(self):
        return

# test environment
if __name__ == "__main__":
    env = MjTipEnv()
    env.make(frame_skip=25, render_mode=True)
    isdone = False
    for epi in range(5):
        print('epi:', epi)
        obs = env.reset()
        while not isdone:
            # time.sleep(0.025)
            # action = np.random.random(2)
            action = np.zeros(2)
            obs, reward, isdone, truncated, _ = env.step(action)
        isdone = False
    env.close()
