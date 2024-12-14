import mujoco
import gymnasium as gym
import mujoco.viewer
import numpy as np
import time

class BipedEnv(gym.Env):
    def __init__(self):
        #* open mujoco viewer directly:
        #* $ python -m mujoco.viewer --mjcf=./mj_envs/model/biped.xml

        # load mujoco model and data
        self.model = mujoco.MjModel.from_xml_path("./mj_envs/model/biped.xml")
        self.data = mujoco.MjData(self.model)
        # dims
        self.action_space_dim = 2
        self.observation_space_dim = 6
        # spaces
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(self.action_space_dim, ), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.observation_space_dim, ), dtype=np.float32)
        # constants
        self.MAX_TORQUE = 10
        self.TOTAL_TIME = 25

    def make(self, frame_skip=25, render_mode=False, sim='mujoco'):
        # set frame skip and step
        self.frame_skip = frame_skip
        self.max_step = int(1000 * self.TOTAL_TIME / frame_skip)
        # render
        self.render_mode = render_mode
        if render_mode:
            self.render()

    def get_state(self):
        # get the current state of the robot
        """
        data.qpos: torso position (3d) + torso Quaternion (4d) + joint position (6d)
        data.qvel: torso velocity (3d) + torso angular velocity (3d) + joint velocity (6d)
        data.qacc: torso acceleration (3d) + torso acceleration (3d) + joint acceleration (6d)
        data.actuator_force: joint torque(6d)
        """
        # print(self.data.qpos)
        qpos = self.data.qpos[7:]
        qvel = self.data.qvel[6:]
        qacc = self.data.qacc[6:]
        qfrc = self.data.actuator_force
        tpos = self.data.qpos[:3]
        tvel = self.data.qvel[:3]
        # print('time:', self.data.time)
        # print('step:', self.time_step)
        obs = np.concatenate([qpos[3:], qvel[3:]]).astype(np.float32)
        # print(obs)
        return obs
    
    def set_state(self, state):
        self.data.qpos[7:] = state
    
    def reset(self, seed=None):
        self.time_step = 0
        self.epi_reward = 0
        # reset the simulation
        mujoco.mj_resetData(self.model, self.data) 
        # self.set_state([0, -0.5, 1., 0, -0.5, 1])
        # get initial observation
        obs = self.get_state()
        return obs, {}
    
    def cal_reward(self, obs, action):
        # TODO: design reward function
        """
        COMMAND_TRACKING
        KEEP_BALANCE
        SMOOTH_MOTIONS
        JONIT_LIMIT
        OPTIMIZE_FOOT_FORCE
        REFERENCE_TRACKING
        """
        # r_frc = 1 - 1 * np.sum(obs[12]**2,
        #                     obs[13]**2,
        #                     obs[14]**2,
        #                     obs[15]**2,
        #                     obs[16]**2,
        #                     obs[17]**2)
        # r_qpos = np.exp(- 1 * np.sum(obs[0]**2,
        #                           obs[1]**2, 
        #                           obs[2]**2, 
        #                           obs[3]**2, 
        #                           obs[4]**2, 
        #                           obs[5]**2))
        # r_qvel = np.exp(- 0.01 * np.sum(obs[6]**2,
        #                              obs[7]**2, 
        #                              obs[8]**2,
        #                              obs[9]**2,
        #                              obs[10]**2,
        #                              obs[11]**2))
        r_frc = 1 - 1 * max(action[0]**2,
                            action[1]**2,
                            action[2]**2)
        r_qpos = np.exp(- 2 * max(obs[0]**2,
                                  obs[1]**2, 
                                  obs[2]**2))
        r_qvel = np.exp(- 0.01 * max(obs[3]**2,
                                     obs[4]**2, 
                                     obs[5]**2))
        reward = 0.5 * r_qpos + 0.2 * r_qvel + 0.3 * r_frc
        # print(r_frc, r_qpos, r_qvel, r_height, reward)
        # print(reward)
        return reward
    
    def cal_isdone(self, obs):
        isdone = False
        if (
            self.time_step >= self.max_step or
            self.data.qpos[2] < 0.3 or
            self.data.qpos[2] > 0.57 
        ):
            isdone = True
            # episode information
            print('epi_step:', self.time_step, ', epi_reward:', self.epi_reward, '\n')
        return isdone
    
    def step(self, action):
        action = np.array([0, *action, 0, *action])
        self.time_step += 1
        # time.sleep(self.frame_skip / 1000)
        # set torque
        self.data.ctrl[:] = self.MAX_TORQUE * action
        # step simulation
        mujoco.mj_step(self.model, self.data)    
        # get observation
        obs = self.get_state()
        # calculate reward
        reward = self.cal_reward(obs, action[:3])
        self.epi_reward += reward
        isdone = self.cal_isdone(obs)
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
    for epi in range(50):
        print('epi:', epi)
        obs = env.reset()
        while not isdone:
            # time.sleep(0.025)
            action = np.random.random(6)
            # action = np.zeros(6)
            obs, reward, isdone, truncated, _ = env.step(action)
        isdone = False
    env.close()
