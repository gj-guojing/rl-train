import zmq
from utils.rl_utils import *
import torch
import struct
import random

def encode_binary_data(data):
    """to encode action to binary data

    Args:
        data (numpy.array): action data from policy net

    Returns:
        str: encoded data in string format
    """
    data_len = len(data)
    header = struct.pack('I', data_len)
    data_bytes = struct.pack(f'{data_len}d', *data)
    encoded_data = header + data_bytes

    return encoded_data

class Zmqmsg():
    """to communicate with zmq
    """
    def __init__(self) -> None:
        """to init Zmqmsg
        """
        port = '8099'
        socket_addr = 'tcp://*:' + port
        context = zmq.Context()
        self.socket = context.socket(zmq.REP)
        self.socket.bind(socket_addr)
        print('connect')
        self.msg_buffer = [0, 0]  # last action

        pass
        
# data: [joint1, joint2, joint3, w1, w2, w3, x, y, angle, vx, vy, wz, ax, ay, bz, ja1, ja2, ja3]
# obs: [general_motion_x, general_motion_y, general_motion_yaw,
#       general_motion_v_x, general_motion_v_y, general_motion_w_z,
#       joint_1_p, joint_2_p, joint_1_v, joint_2_v,
#       joint_1_f, joint_2_f]

    def get_request(self):
        """to recieve and parse message from zmq

        Returns:
            np.array: parsed state data
        """
        message = self.socket.recv()
        # print('message: ', message)
        s = list(struct.unpack('d'*18, message[4:148]))
        state = np.array([*s[6:12], *s[1:3], *s[4:6], *self.msg_buffer])

        return state

    def send_msg(self, data):
        """to send encoded binary data of action

        Args:
            data (np.array): _description_
        """
        # packed_data = struct.pack('dd', *data)
        packed_data = encode_binary_data(10 * data)
        # print('send: ', packed_data)
        self.socket.send(packed_data)

# zmq
zmqmsg = Zmqmsg()

# load model
task_name = '1213_1e6_mod_rew3'
trained_actor = torch.load('./actor/' + task_name + '.pt')         
policy = Policy(trained_actor, observation_space_dim=12, net_dim=[64, 64])

torque = 10
total_reward = 0
step = 0

state = zmqmsg.get_request()  # init

while True:

    step += 1
    
    if(step % 25 == 1):  # update action every 25 ms
        # action = [-0.01, 0]    
        action = policy.state_to_action(state*random.gauss(1,0.2))*random.gauss(1,0.2)  # add gaussian noise
        zmqmsg.msg_buffer = action  # update last action
        print('\nstep: ', int(step / 25) + 1)
        print('state: ', state)
        print('action: ', action)
    
    zmqmsg.send_msg(action)
    state = zmqmsg.get_request()
    
