import numpy as np

def PD_controller(s):
    """ 
    s = [j0p, j1p, j2p, j0v, j1v, j2v]
    """
    kp = 10
    kd = 0.1
    p = np.array([s[1], s[2]])
    dp = np.array([s[4], s[5]])
    torque = - kp * p - kd * dp
    # print(p, dp, torque)
    return torque

print(PD_controller(s=[0,1,2,0,1,2]))