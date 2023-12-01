# import
import json
from struct import *
import time

class Msg:
    def __init__(self, buffer):
        self.buffer = buffer
        temp = bytearray(self.buffer)
        self.size, self.id, self.type, self.reserved1, self.reserved2, self.reserved3 = unpack("!IIdddd", temp[:40])
        self.data = temp[40:]
        # self.jsData = json.loads(self.data)
    
    def make(str, header=None):
        if (header is None):
            header = bytearray(40)
        header[0] = len(str)
        data = bytearray(40 + len(str))
        data[0:40] = header
        str_array = bytearray()
        str_array.extend(map(ord, str))
        data[40:] = str_array
        return Msg(data)

class Command:
   def __init__(self, msg, callback):
      self.msg = msg
      self.callback = callback

class RobotSocket:
    def __init__(self, ws):
        self.websocket = ws
        self.cmd_map = dict()
        self.cmd_reserved1 = 1000
    
    def connect(self):
        self.cmd_map = dict()
        self.cmd_reserved1 = time.time()

    def sendCmd(self, cmdStr, successCallback=None):
        # print("send msg", cmdStr)
        msg = Msg.make(cmdStr)
        msg.reserved1 = time.time()
        if (msg.reserved1 <= self.cmd_reserved1):
          msg.reserved1 = self.cmd_reserved1 + 1
        self.cmd_reserved1 = msg.reserved1
        try: 
            self.websocket.send(msg.buffer)
            obs = successCallback(Msg(self.websocket.recv()))
            return obs
        except:
           print("send failed")

# 发给sire的指令
def cmd(action=[0, 0], step=25, reset=0):

    cmd = "sim_act -a={%f,%f} -s=%d -r=%f" % (action[0], action[1], step, reset)   

    return cmd

# 解析sire返回的指令
def success_callback(msg):

    # 解析json字符串
    data_dict = json.loads(msg.data.decode('utf-8'))
    # print(data_dict)

    # 解析字典
    general_motion_p = data_dict['general_motion_p'][0] 
    general_motion_v = data_dict['general_motion_v'][0]
    motors_p = data_dict['motors_p']
    motors_v = data_dict['motors_v']
    motors_f = data_dict['motors_a']

    # 合并列表（取不为0的值）
    gm_p = [general_motion_p[0], general_motion_p[1], general_motion_p[3]]
    gm_v = [general_motion_v[0], general_motion_v[1], general_motion_v[5]]
    obs_list = gm_p + gm_v + motors_p + motors_v + motors_f
    # print(obs_list)

    return obs_list
