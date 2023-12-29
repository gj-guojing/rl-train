# import
import numpy as np 
import matplotlib.pyplot as plt
from utils.model import TIPModel

class Trajectory():
    """ Plans trajectories of each joint.
    """
    def __init__(self, stable_time=2, dt=0.025) -> None:
        """ Sets TIP model and inits Trajectory.

        Args:
            stable_time (int, optional): stable time. Defaults to 2.
            dt (float, optional): time of a step. Defaults to 0.025.
        """
        self.tip_model = TIPModel()
        self.stable_time = stable_time
        self.dt = dt

    def set_target(self, target):
        """ Sets target position of end.

        Args:
            target (list): target x and y position
        """
        self.tip_model.set_target(target)

    def get_init_q(self):
        """ Gets initial joint angles.

        Returns:
            self.q_0 (list): initial joint angles
        """
        self.q_0 = [np.pi / 2, 0, 0]
        
        return self.q_0
    
    def get_desired_q(self):
        """ Gets desired joint angles.

        Returns:
            self.q_d (list): desired joint angles
        """
        self.q_d = list(self.tip_model.inverse_kinematics()[0:3])

        return self.q_d

    def poly(self, t, coef):
        """ Uses 5-order polynomial to calculate joint angle.

        Args:
            t (np.array): time array
            coef (list): coefficients of polynomial

        Returns:
            (double): value of joint angle
        """
        a, b, c, d, e, f = coef
        return a * t**5 + b * t**4 + c * t**3 + d * t**2 + e * t + f
    
    def dpoly(self, t, coef):
        """ Calculates 1st derivative of 5-order polynomial
        """
        a, b, c, d, e, f = coef
        return a * 5 * t**4 + b * 4 * t**3 + c * 3 * t**2 + d * 2 * t + e 
    
    def ddpoly(self, t, coef):
        """ Calculates 2nd derivative of 5-order polynomial.
        """
        a, b, c, d, e, f = coef
        return a * 20 * t**3 + b * 12 * t**2 + c * 6 * t + d * 2 
    
    def plan(self, _isdisp=False):
        """ Plans trajectories of each joint.

        Args:
            _isdisp (bool, optional): whether to display figures of plan. Defaults to False.

        Returns:
            trajectory (list): list of joint angle, velocity, acceleration and end arrays
        """
        t = self.stable_time
        time = np.arange(0, t + self.dt, self.dt)
        # print(time)
        joint_angle = np.zeros((len(time), 3))
        joint_velo = np.zeros((len(time), 3))
        joint_acce = np.zeros((len(time), 3))
        q_0 = self.get_init_q()
        q_d = self.get_desired_q()
        for i in range(3):
            # solve coef of poly
            # q(0) = q_0, q(t) = q_d, v(0) = v(t) = a(0) = a(t) = 0
            coef = np.linalg.solve([[0, 0, 0, 0, 0, 1],
                                    [t**5, t**4, t**3, t**2, t, 1],
                                    [0, 0, 0, 0, 1, 0],
                                    [5*t**4, 4*t**3, 3*t**2, 2*t, 1, 0],
                                    [0, 0, 0, 2, 0, 0],
                                    [20*t**3, 12*t**2, 6*t, 2, 0, 0]],
                                    [q_0[i], q_d[i], 0, 0, 0, 0])
            # interpolation 
            joint_angle[:, i] = self.poly(time, coef)
            joint_velo[:, i] = self.dpoly(time, coef)
            joint_acce[:, i] = self.ddpoly(time, coef)  
        # calculate end traj
        end_traj = self.tip_model.forward_kinematics(joint_angle[:,0], joint_angle[:,1], joint_angle[:,2])
        trajectory = [joint_angle, joint_velo, joint_acce, *end_traj]
        # display traj curves
        if _isdisp:
            plt.figure(figsize=(10, 10))
            for i in range(3):
                # angle
                plt.subplot(311)
                plt.plot(time, joint_angle[:, i])
                plt.title('angle')
                # velocity
                plt.subplot(312)
                plt.plot(time, joint_velo[:, i])
                plt.title('velocity')
                # acceleration
                plt.subplot(313)
                plt.plot(time, joint_acce[:, i])
                plt.title('acceleration')
                plt.xlabel('time (s)')
            plt.show()

        return trajectory

    def disp_trajectory(self): 
        """ Displays video of planned trajectory
        """  
        _time = np.arange(0, self.stable_time + 0.025, 0.025)
        joint_angle = self.plan()[0]
        plt.figure(figsize=(5, 5))
        plt.ion() 
        for i in range(len(_time)):
            plt.clf()
            self.tip_model.disp_model(*joint_angle[i])
            plt.xlim([-0.65, 0.65])
            plt.ylim([0, 1.3])
            plt.pause(0.001)
        plt.show()
    
if __name__ == "__main__":
    traj = Trajectory()
    traj.set_target(target=[0.2, 0.7])
    # print('init: ', traj.get_init_q())
    # print('des:  ', traj.get_desired_q())
    traj.plan(_isdisp=True)
    # traj.disp_trajectory()
