#import
from mj_envs.tip import *

class TipNewEnv(TipEnv):
    def __init__(self):
        #* open mujoco viewer directly:
        #* $ python -m mujoco.viewer --mjcf=./mj_envs/model/tip_1203.xml
        super().__init__()

    def make(self, frame_skip=25, render_mode=False, sim=None):
        # set simulation platform
        self.sim = sim

        if self.sim == "mujoco":
            self.model = mujoco.MjModel.from_xml_path("./mj_envs/model/tip_1203.xml")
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
        self.noise_scale_q = 0.002
        self.noise_scale_v = 0.01
        # cur
        self.is_cur = True
        self.stage = 1 if self.is_cur else 3

    def mj_get_state(self):
        obs = super().mj_get_state()
        return obs
    
    def mj_set_state(self, state):
        super().mj_set_state(state)
    
    def mj_exfrc(self, exfrc, t_start, t_end):
        super().mj_exfrc(exfrc, t_start, t_end)

    def mj_rdexf(self, exf_max):
        super().mj_rdexf(exf_max)

    def reset(self, seed=None):
        obs, _ = super().reset(seed)
        return obs, {}
    
    def cal_reward(self, obs, action):
        reward = super().cal_reward(obs, action)
        return reward
    
    def cal_isdone(self, obs):
        isdone = super().cal_isdone(obs)
        return isdone
    
    def multi_mj_step(self, action, step): 
        super().multi_mj_step(action, step)

    def step(self, action):
        self.time_step += 1
        _action = self.MAX_TORQUE * np.array([0, *action])
        # _action = self.MAX_TORQUE * action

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
            obs = np.array(self.rws.sendCmd(cmd(action=_action, 
                                                step=self.frame_skip), 
                                            success_callback_new)[0:6]).astype(np.float32)  # simu with sire
            obs[0] -= np.pi/2

        # sensor noise
        if self.is_noise:
            noise_q = np.random.uniform(-self.noise_scale_q, self.noise_scale_q, 3)
            noise_v = np.random.uniform(-self.noise_scale_v, self.noise_scale_v, 3)
            noise = [*noise_q, *noise_v]
            print("add noise =", noise)
            obs += noise

        reward = self.cal_reward(obs, action)
        # print(obs, reward)
        isdone = self.cal_isdone(obs)
        self.epi_reward += reward

        # render the simulation
        if self.render_mode and self.sim == "mujoco":
            self.viewer.sync()

        # buffer
        self.last_action = action
        self.last_obs = obs
        
        return obs, reward, isdone, False, {}

    def render(self):
        super().render()
    
    def close(self):
        super().close()
