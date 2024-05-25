# import
import zmq
import torch
import struct
import random
from utils.net import *

def encode_binary_data(data):
    """ Encodes action to binary data.

    Args:
        data (numpy.array): action data from policy net

    Returns:
        encoded_data (str): encoded data in string format
    """
    data_len = len(data)
    header = struct.pack('I', data_len)
    data_bytes = struct.pack(f'{data_len}d', *data)
    encoded_data = header + data_bytes

    return encoded_data

class Zmqmsg():
    """ Communicates with zmq.
    """
    def __init__(self) -> None:
        """ Inits Zmqmsg connection.
        """
        port = '8099'
        socket_addr = 'tcp://*:' + port
        context = zmq.Context()
        self.socket = context.socket(zmq.REP)
        self.socket.bind(socket_addr)
        print('connect')
        self.msg_buffer = [0, 0]  # last action
        
# zmq data: [joint1, joint2, joint3, w1, w2, w3, x, y, angle, vx, vy, wz, ax, ay, bz, ja1, ja2, ja3]
# obs: [general_motion_x, general_motion_y, general_motion_yaw,
#       general_motion_v_x, general_motion_v_y, general_motion_w_z,
#       joint_1_p, joint_2_p, joint_1_v, joint_2_v,
#       joint_1_f, joint_2_f]

    def get_request(self):
        """ Receives and parse message from zmq.

        Returns:
            state (np.array): parsed state data
        """
        message = self.socket.recv()
        # print('message: ', message)
        s = list(struct.unpack('d'*18, message[4:148]))
        state = np.array([*s[6:12], *s[1:3], *s[4:6], *self.msg_buffer])

        return state

    def send_msg(self, data):
        """ Sends encoded binary data of action.

        Args:
            data (np.array): action data from policy net in [-1, 1]
        """
        # packed_data = struct.pack('dd', *data)
        torque = 10  # scaling
        packed_data = encode_binary_data(torque * data)
        # print('send: ', packed_data)
        self.socket.send(packed_data)

if __name__ == '__main__':
    # zmq
    zmqmsg = Zmqmsg()
    # load model
    task_name = '010622_target_[0.2,0.7]'
    trained_actor = torch.load('./saves/actor/' + task_name + '.pt')         
    policy = Policy(trained_actor, observation_space_dim=12, net_dim=[64, 64])
    # init
    total_reward = 0
    step = 0
    state = zmqmsg.get_request()

    while True:
        step += 1
        # update action every 25 ms
        if(step % 25 == 1):
            # action = [-0.01, 0]    
            # action = policy.state_to_action(state*random.gauss(1,0.2))*random.gauss(1,0.2) # add gaussian noise
            action = policy.state_to_action(state) 
            zmqmsg.msg_buffer = action  # update last action
            print('\nstep: ', int(step / 25) + 1)
            print('state: ', state)
            print('action: ', action)     
        zmqmsg.send_msg(action)
        state = zmqmsg.get_request()
        
