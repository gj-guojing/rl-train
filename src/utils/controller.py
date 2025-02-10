import numpy as np
from scipy.linalg import solve_discrete_are

def pd_controller(target, pos, vel, kp, kd):
    # print(target, pos, vel, kp, kd)
    # print(kp * (target - pos) + kd * (0 - vel))
    return kp * (target - pos) + kd * (0 - vel)

class PID:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_integral = 10
        self.max_output = 1000
        self.reset()
    
    def reset(self):
        self.integral = 0.0
        self.error_last = 0.0

    def calculate(self, target, actual):
        error = target - actual                
        self.integral += error
        self.integral = clamp(self.integral, self.max_integral)    
        differential = error - self.error_last 
        # print(error, self.integral, differential)
        # calculate
        output = self.kp * error + self.ki * self.integral + self.kd * differential
        output = clamp(output, self.max_output)
        # update
        self.error_last = error
        # print(output)
        return output

def clamp(value, u_bar):
    return np.maximum(-u_bar, np.minimum(value, u_bar))

def si(x):
    """Define the si function as sin(x) / x with handling for x = 0."""
    return 1.0 if x == 0 else np.sin(x) / x

def utpr_lti(T, x):
    # Define constants
    g = 9.81
    l_1, lg_1 = 0.325, 0.245436
    l_2, lg_2 = 0.2, 0.165468
    l_3, lg_3 = 0.2, 0.127337
    m1, m2, m3 = 1.915, 1.469, 1.141
    J1, J2, J3 = 0.025720752, 0.007667511, 0.004949014

    # Dissect states
    theta = x[:3]
    omega = x[3:]

    # Intermediate variables
    a1 = J1 + m1 * lg_1**2 + (m2 + m3) * l_1**2
    a2 = J2 + m2 * lg_2**2 + m3 * l_2**2
    a3 = (m2 * lg_2 + m3 * l_2) * l_1
    a4 = J3 + m3 * lg_3**2
    a5 = m3 * l_1 * lg_3
    a6 = m3 * l_2 * lg_3

    b1 = (m1 * lg_1 + m2 * l_1 + m3 * l_1) * g
    b2 = (m2 * lg_2 + m3 * l_2) * g
    b3 = m3 * lg_3 * g

    # Equations of motion matrices
    M = np.array([
        [a1 + a2 + a4 + 2 * a5 * np.cos(theta[1] + theta[2]) + 2 * a3 * np.cos(theta[1]) + 2 * a6 * np.cos(theta[2]), 
         a2 + a4 + a3 * np.cos(theta[1]) + a5 * np.cos(theta[1] + theta[2]) + 2 * a6 * np.cos(theta[2]), 
         a4 + a5 * np.cos(theta[1] + theta[2]) + a6 * np.cos(theta[2])],
        [a2 + a4 + a3 * np.cos(theta[1]) + a5 * np.cos(theta[1] + theta[2]) + 2 * a6 * np.cos(theta[2]), 
         a2 + a4 + 2 * a6 * np.cos(theta[2]), 
         a4 + a6 * np.cos(theta[2])],
        [a4 + a5 * np.cos(theta[1] + theta[2]) + a6 * np.cos(theta[2]), 
         a4 + a6 * np.cos(theta[2]), 
         a4]
    ])

    C = np.array([
        [-a5 * (omega[1] + omega[2]) * np.sin(theta[1] + theta[2]) - a3 * omega[1] * np.sin(theta[1]) - a6 * omega[2] * np.sin(theta[2]), 
         -a5 * (omega[0] + omega[1] + omega[2]) * np.sin(theta[1] + theta[2]) - a3 * (omega[0] + omega[1]) * np.sin(theta[1]) - a6 * omega[2] * np.sin(theta[2]), 
         -(omega[0] + omega[1] + omega[2]) * (a5 * np.sin(theta[1] + theta[2]) + a6 * np.sin(theta[2]))],
        [a5 * omega[0] * np.sin(theta[1] + theta[2]) + a3 * omega[0] * np.sin(theta[1]) - a6 * omega[2] * np.sin(theta[2]), 
         -a6 * theta[2] * np.sin(theta[2]), 
         -a6 * (omega[0] + omega[1] + omega[2]) * np.sin(theta[2])],
        [a5 * omega[0] * np.sin(theta[1] + theta[2]) + a6 * (omega[0] + omega[1]) * np.sin(theta[2]), 
         a6 * (omega[0] + omega[1]) * np.sin(theta[2]), 
         0]
    ])

    K = np.array([
        [-b1 * si(theta[0]) - b2 * si(theta[0] + theta[1]) - b3 * si(theta[0] + theta[1] + theta[2]), 
         -b2 * si(theta[0] + theta[1]) - b3 * si(theta[0] + theta[1] + theta[2]), 
         -b3 * si(theta[0] + theta[1] + theta[2])],
        [-b2 * si(theta[0] + theta[1]) - b3 * si(theta[0] + theta[1] + theta[2]), 
         -b2 * si(theta[0] + theta[1]) - b3 * si(theta[0] + theta[1] + theta[2]), 
         -b3 * si(theta[0] + theta[1] + theta[2])],
        [-b3 * si(theta[0] + theta[1] + theta[2]), 
         -b3 * si(theta[0] + theta[1] + theta[2]), 
         -b3 * si(theta[0] + theta[1] + theta[2])]
    ])

    Mi = np.linalg.inv(M)

    # Define state-space model
    A = np.block([
        [np.zeros((3, 3)), np.eye(3)],
        [-Mi @ K, -Mi @ C]
    ])
    B = np.vstack([np.zeros((3, 2)), Mi[:, 1:3]])
    C = np.hstack([np.eye(3), np.zeros((3, 3))])

    if T is not None:
        A = np.eye(A.shape[0]) + T * A
        B = T * B

    return A, B, C


def utpr_lqr(x):
    # 打印状态变量
    # print(x)

    ii = 0
    Q = np.diag([1000, 500, 200, 1000, 500, 200])
    # Q = np.diag([1000, 500, 200, 10000, 200, 100])
    R = np.diag([10, 10])

    # 设置参数
    T = 0.01
    u_bar = np.array([10, 10])
    
    # 计算 A, B 矩阵
    A, B, C = utpr_lti(T, x)  # 确保 utpr_lti 函数已定义
    # print(A,B)
    ref = np.array([0., 0., -0., 0., 0., 0.])

    # 计算 LQR 增益矩阵
    P = solve_discrete_are(A, B, Q, R)
    F = np.linalg.inv(B.T @ P @ B + R) @ (B.T @ P @ A)
    F = -F
    # print(F)

    # 计算控制输入 u
    ii += 1
    u = clamp(F @ (x - ref), u_bar)

    return u * 0.1

# frc_coe="{0.716819651138463,0.0883552112396019,0.0299026086451115}"/>
# frc_coe="{0.564186297033978,-0.0124399781118939,-0.0144814049341108}"/>
# frc_coe="{0.410788179496041,-0.0176286454882691,0.0113473890010838}"/>

# def set_frc_coe():
class friction:
    def __init__(self):
        self.frc_coe = np.array([[0.716819651138463,  0.0883552112396019,  0.0299026086451115],
                                 [0.564186297033978, -0.0124399781118939, -0.0144814049341108],
                                 [0.410788179496041, -0.0176286454882691,  0.0113473890010838]])
        
    def s_sgn(self, value):
        return [0 if np.isclose(num, 0, atol=1e-2) else np.sign(num) for num in value]
            
    def cal_friction(self, v, a):
        _friction = np.random.uniform(0.9, 1.1) * self.frc_coe[:,0] * self.s_sgn(v) + \
                    np.random.uniform(0.9, 1.1) * self.frc_coe[:,1] * v + \
                    np.random.uniform(0.9, 1.1) * self.frc_coe[:,2] * a
        return np.random.uniform(0.9, 1.1) * _friction
    
if __name__ == "__main__":
    mf = friction()
    mf.cal_friction(v=[0.001, -0.01, 1], a=[100, -100, 100])