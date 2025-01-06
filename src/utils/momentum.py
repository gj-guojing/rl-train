#import
import numpy as np

class Momentum():
    def __init__(self):
        # constant
        self.g = 9.81
        self.l1 = 0.2
        self.lg1 = 0.13666
        self.l2 = 0.2
        self.lg2 = 0.1575
        self.l3 = 0.2
        self.lg3 = 0.1211
        self.m1 = 1.86317
        self.m2 = 1.51346
        self.m3 = 1.0493
        self.J1 = 12742.895e-6
        self.J2 = 8698.776e-6
        self.J3 = 5254.811e-6
        self.cal_const()
    
    def cal_const(self):
        self.a1 = self.J1 + self.m1 * self.lg1**2 + (self.m2 + self.m3) * self.l1**2
        self.a2 = self.J2 + self.m2 * self.lg2**2 + self.m3 * self.l2**2
        self.a3 = (self.m2 * self.lg2 + self.m3 * self.l2) * self.l1
        self.a4 = self.J3 + self.m3 * self.lg3**2
        self.a5 = self.m3 * self.l1 * self.lg3
        self.a6 = self.m3 * self.l2 * self.lg3
        self.b1 = (self.m1 * self.lg1 + self.m2 * self.l1 + self.m3 * self.l1) * self.g
        self.b2 = (self.m2 * self.lg2 + self.m3 * self.l2) * self.g
        self.b3 = (self.m3 * self.lg3) * self.g
        self.m = self.m1 + self.m2 + self.m3

    def cal_M(self, theta):
        return np.array([
            [self.a1 + self.a2 + self.a4 + 2 * self.a5 * np.cos(theta[1] + theta[2]) + 2 * self.a3 * np.cos(theta[1]) + 2 * self.a6 * np.cos(theta[2]),
             self.a2 + self.a4 + self.a3 * np.cos(theta[1]) + self.a5 * np.cos(theta[1] + theta[2]) + 2 * self.a6 * np.cos(theta[2]),
             self.a4 + self.a5 * np.cos(theta[1] + theta[2]) + self.a6 * np.cos(theta[2])],
            [self.a2 + self.a4 + self.a3 * np.cos(theta[1]) + self.a5 * np.cos(theta[1] + theta[2]) + 2 * self.a6 * np.cos(theta[2]),
             self.a2 + self.a4 + 2 * self.a6 * np.cos(theta[2]),
             self.a4 + self.a6 * np.cos(theta[2])],
            [self.a4 + self.a5 * np.cos(theta[1] + theta[2]) + self.a6 * np.cos(theta[2]),
             self.a4 + self.a6 * np.cos(theta[2]),
             self.a4]
        ])

    def cal_L(self, state):
        M = self.cal_M(state[0:3])
        return np.array(M[0]) @ state[3:6]
    
    def cal_dL(self, state):
        return self.b1 * np.sin(state[0]) + self.b2 * np.sin(state[0] + state[1]) + self.b3 * np.sin(state[0] + state[1] + state[2])
    
    def get_L_and_dL(self, state):
        return self.cal_L(state), self.cal_dL(state)
    
if __name__ == "__main__":
    m = Momentum()
    s = [0.08, 0, 0, 0, 0, 0]
    print(m.cal_L(s))