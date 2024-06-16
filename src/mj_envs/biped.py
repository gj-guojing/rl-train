import mujoco
import gymnasium as gym
import mujoco.viewer
import numpy as np

class BipedEnv(gym.Env):
    def __init__(self):
        # load the mujoco model
        self.model = mujoco.MjModel.from_xml_path("./mj_envs/model/my_biped.xml")
        #* python -m mujoco.viewer --mjcf=./mj_envs/model/my_biped.xml
        self.data = mujoco.MjData(self.model)
        # dims
        # self.num_joints = self.model.njnt
        self.action_space_dim = 6
        self.observation_space_dim = 12
        # spaces
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(self.action_space_dim, ), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.observation_space_dim, ), dtype=np.float32)
        # time
        self.total_time = 10

    def make(self, frame_skip=25, render_mode=False):
        # set frame skip and step
        self.frame_skip = frame_skip
        self.MAX_STEP = int(1000 * self.total_time / frame_skip)
        # set max torque
        self.MAX_TORQUE = 10
        # render
        self.render_mode = render_mode
        if render_mode:
            self.render()

    def get_obs(self):
        # get the current state of the robot
        qpos = self.data.qpos[:]
        qvel = self.data.qvel[:]
        # print('time:', self.data.time)
        print('step:', self.time_step)
        print('qpos:', qpos, '\rqvel:', qvel)
        obs = np.concatenate([qpos, qvel])
        return obs
    
    def reset(self, seed=None):
        self.time_step = 0
        self.epi_reward = 0
        # reset the simulation
        mujoco.mj_resetData(self.model, self.data) 
        # get initial observation
        obs = self.get_obs()
        return obs, {}
    
    def cal_reward(self):
        return 0.0
    
    def cal_isdone(self):
        isdone = False
        if self.time_step >= self.MAX_STEP:
            isdone = True
        return isdone
    
    def step(self, action):
        self.time_step += 1
        # set torque
        self.data.ctrl[:] = self.MAX_TORQUE * action
        # step simulation
        mujoco.mj_step(self.model, self.data)    
        # get observation
        obs = self.get_obs()
        # calculate reward
        reward = self.cal_reward()
        self.epi_reward += reward
        isdone = self.cal_isdone()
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
    env = BipedEnv()
    env.make(frame_skip=25, render_mode=True)
    isdone = False
    for epi in range(5):
        print(epi)
        obs = env.reset()
        while not isdone:
            action = env.action_space.sample() 
            obs, reward, isdone, truncated, _ = env.step(action)
        isdone = False
    env.close()
