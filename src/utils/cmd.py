# import
import json
from struct import unpack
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

def cmd(action=[0, 0], step=25, reset=0, delay=0, position=[0, 0, 0], random_coefficient = 0.1):
    """ Transfers number to command sent to sire.

    Args:
        action (list, optional): a. Defaults to [0, 0].
        step (int, optional): s. Defaults to 25.
        reset (int, optional): r. Defaults to 0.
        delay (int, optional): d. Defaults to 0.
        position (list, optional): p. Defaults to [0, 0, 0].

    Returns:
        cmd (str): command sent to sire
    """
    cmd = "sim_act -a={%f,%f} -s=%d -r=%d" % (*action, step, reset)   
    if delay != 0:
        cmd += " -d=%d" % (delay)
    if (reset > 0) and (position != [0, 0, 0]):
        cmd += " -p={%f,%f,%f}" % (position[0], position[1], position[2])
    if reset == 2:
        cmd += " -c=%f" % (random_coefficient)
    # print(cmd)

    return cmd

def cmd_one_link(action=[0], step=25, reset=0, delay=0, position=[0]):
    """ Transfers number to command sent to sire.

    Args:
        action (list, optional): a. Defaults to [0].
        step (int, optional): s. Defaults to 25.
        reset (int, optional): r. Defaults to 0.
        delay (int, optional): d. Defaults to 0.
        position (list, optional): p. Defaults to [0].

    Returns:
        cmd (str): command sent to sire
    """
    cmd = "sim_act -a={%f} -s=%d -r=%f" % (*action, step, reset)   
    if delay != 0:
        cmd += " -d=%f" % (delay)
    if (reset > 0) and (position != [0]):
        cmd += " -p={%f}" % (position[0])
    # print(cmd)

    return cmd

def cmd_two_link(action=[0, 0], step=25, reset=0, delay=0, position=[0, 0]):
    """ Transfers number to command sent to sire.

    Args:
        action (list, optional): a. Defaults to [0, 0].
        step (int, optional): s. Defaults to 25.
        reset (int, optional): r. Defaults to 0.
        delay (int, optional): d. Defaults to 0.
        position (list, optional): p. Defaults to [0, 0].

    Returns:
        cmd (str): command sent to sire
    """
    cmd = "sim_act -a={%f,%f} -s=%d -r=%f" % (*action, step, reset)   
    if delay != 0:
        cmd += " -d=%f" % (delay)
    if (reset > 0) and (position != [0, 0]):
        cmd += " -p={%f,%f}" % (position[0], position[1])
    # print(cmd)

    return cmd

def cmd_3a(action=[0, 0, 0], step=25, reset=0, delay=0, position=[0, 0, 0], random_coefficient = 0.1):
    """ Transfers number to command sent to sire.

    Args:
        action (list, optional): a. Defaults to [0, 0, 0].
        step (int, optional): s. Defaults to 25.
        reset (int, optional): r. Defaults to 0.
        delay (int, optional): d. Defaults to 0.
        position (list, optional): p. Defaults to [0, 0, 0].

    Returns:
        cmd (str): command sent to sire
    """
    cmd = "sim_act -a={%f,%f,%f} -s=%d -r=%d" % (*action, step, reset)   
    if delay != 0:
        cmd += " -d=%d" % (delay)
    if (reset > 0) and (position != [0, 0, 0]):
        cmd += " -p={%f,%f,%f}" % (position[0], position[1], position[2])
    if reset == 2:
        cmd += " -c=%f" % (random_coefficient)
    # print(cmd)

    return cmd

def success_callback(msg):
    """ Parses information returned from sire.

    Args:
        msg (str): observation in json format sent by sire

    Returns:
        obs_list (list): list of observation
    """
    # parse json string
    data_dict = json.loads(msg.data.decode('utf-8'))
    # print(data_dict)
    # parse dict
    general_motion_p = data_dict['general_motion_p'][0] 
    general_motion_v = data_dict['general_motion_v'][0]
    motors_p = data_dict['motors_p']
    motors_v = data_dict['motors_v']
    motors_a = data_dict['motors_a']
    # merge list of all obs
    gm_p = [general_motion_p[0], general_motion_p[1], general_motion_p[3]]
    gm_v = [general_motion_v[0], general_motion_v[1], general_motion_v[5]]
    obs_list = gm_p + gm_v + motors_p + motors_v + motors_a
    # print(obs_list)

    return obs_list

# obs = [j0p, j1p, j2p, j0v, j1v, j2v, x, y, q, vx, vy, wz, j1f, j2f]
def success_callback_new(msg):
    """ Parses information returned from sire.

    Args:
        msg (str): observation in json format sent by sire

    Returns:
        obs_list (list): list of observation
    """
    # parse json string
    data_dict = json.loads(msg.data.decode('utf-8'))
    # print(data_dict)
    # parse dict
    joint_p = data_dict['joint_p'][5]
    joint_v = data_dict['joint_v'][5]
    motors_p = data_dict['motors_p']
    motors_v = data_dict['motors_v']
    general_motion_p = data_dict['general_motion_p'][0] 
    general_motion_v = data_dict['general_motion_v'][0]
    # merge list of all obs
    gm_p = [general_motion_p[0], general_motion_p[1], general_motion_p[3]]
    gm_v = [general_motion_v[0], general_motion_v[1], general_motion_v[5]]
    obs_list = [joint_p, *motors_p, joint_v, *motors_v, *gm_p, *gm_v]
    # print(obs_list)

    return obs_list

# obs = [j0p, j0v]
def success_callback_12_link(msg):
    """ Parses information returned from sire.

    Args:
        msg (str): observation in json format sent by sire

    Returns:
        obs_list (list): list of observation
    """
    # parse json string
    data_dict = json.loads(msg.data.decode('utf-8'))
    # print(data_dict)
    # parse dict
    motors_p = data_dict['motors_p']
    motors_v = data_dict['motors_v']
    # merge list of all obs
    obs_list = [*motors_p, *motors_v]
    # print(obs_list)

    return obs_list

def success_callback_3a(msg):
    """ Parses information returned from sire.

    Args:
        msg (str): observation in json format sent by sire

    Returns:
        obs_list (list): list of observation
    """
    # parse json string
    data_dict = json.loads(msg.data.decode('utf-8'))
    # print(data_dict)
    # parse dict
    joint_p = data_dict['joint_p'][5]
    joint_v = data_dict['joint_v'][5]
    motors_p = data_dict['motors_p']
    motors_v = data_dict['motors_v']
    motors_a = data_dict['motors_a']
    general_motion_p = data_dict['general_motion_p'][0] 
    general_motion_v = data_dict['general_motion_v'][0]
    # merge list of all obs
    gm_p = [general_motion_p[0], general_motion_p[1], general_motion_p[3]]
    gm_v = [general_motion_v[0], general_motion_v[1], general_motion_v[5]]
    obs_list = [*motors_p, *motors_v, *motors_a]
    # print("obs =", motors_p)
    # print("vel =", motors_v)
    # print("acc1 =", motors_a)

    return obs_list