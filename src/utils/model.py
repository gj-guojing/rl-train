# import
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

# end_yaw = q1 + q2 + q3
# init: [q1, q2, q3] = [np.pi / 2, 0 deg, 0 deg], end_yaw = np.pi / 2

def adjust_angle(angle, min=-0.5):
    """ Converts angle to [-0.5pi, 1.5pi) or other range
    Args:
        angle (any): unadjusted angles

    Returns:
        angle_ (list): adjusted angles
    """
    angle_ = []
    if isinstance(angle, list):
        for a in angle:
            a_ = a - np.floor((a - min * np.pi) / (2 * np.pi)) * (2 * np.pi)
            angle_.append(a_)
    else:
        angle_ = angle - np.floor((angle - min * np.pi) / (2 * np.pi)) * (2 * np.pi)

    return angle_

class TIPModel():
    """ Calculates kinematics of TIP model.
    """
    def __init__(self, l1=0.4, l2=0.4, l3=0.4, m1=1, m2=1, m3=1) -> None:
        """ Inits physical parameters of each link.

        Args:
            l1 (double): length of first link
            l2 (double): length of second link
            l3 (double): length of third link
            m1 (double): mass of first link
            m2 (double): mass of second link
            m3 (double): mass of third link
        """
        # set length of link
        self.l1 = l1
        self.l2 = l2
        self.l3 = l3
        # set mass of link
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.ms = m1 + m2 + m3

    def forward_kinematics(self, q1, q2, q3):
        """ Calculates forward kinematics.

        Args:
            q1 (double): angle of first joint
            q2 (double): angle of second joint
            q3 (double): angle of third joint

        Returns:
            x (double): x position of end
            y (double): y position of end
            q (double): angle of end
        """
        # print(q1, q2, q3)
        q = adjust_angle(q1 + q2 + q3)
        x = -(self.l1 * np.sin(q1) + self.l2 * np.sin(q1 + q2) + self.l3 * np.sin(q))
        y = self.l1 * np.cos(q1) + self.l2 * np.cos(q1 + q2) + self.l3 * np.cos(q)
        
        return x, y, q
    
    def forward_kinematics_vel(self, jq, jv):
        """ Calculates forward kinematics. TO MODIFY!

        Args:
            q (list): list of joint angles
            v (list): list of joint velocities

        Returns:
            endv: list of velocity of [x, y, q]
        """
        J11 = - self.l3 * np.sin(jq[0] + jq[1] + jq[2]) - self.l2 * np.sin(jq[0] + jq[1]) - self.l1 * np.sin(jq[0])
        J12 = - self.l3 * np.sin(jq[0] + jq[1] + jq[2]) - self.l2 * np.sin(jq[0] + jq[1])
        J13 = - self.l3 * np.sin(jq[0] + jq[1] + jq[2])
        J21 = self.l3 * np.cos(jq[0] + jq[1] + jq[2]) + self.l2 * np.cos(jq[0] + jq[1]) + self.l1 * np.cos(jq[0])
        J22 = self.l3 * np.cos(jq[0] + jq[1] + jq[2]) + self.l2 * np.cos(jq[0] + jq[1])
        J23 = self.l3 * np.cos(jq[0] + jq[1] + jq[2])
        endv = [J11 * jv[0] + J12 * jv[1] + J13 * jv[2],
                J21 * jv[0] + J22 * jv[1] + J23 * jv[2],
                np.sum(jv)]

        return endv


    def get_com(self, q1, q2, q3):
        """ Calculates center of mass of system.

        Args:
            q1 (double): angle of first joint
            q2 (double): angle of second joint
            q3 (double): angle of third joint

        Returns:
            xcom (double): x position of com
            ycom (double): y position of com
        """
        q = q1 + q2 + q3
        # com of link 1
        xcom1 = self.l1 * np.sin(q1) * 0.13666 / 0.2
        ycom1 = self.l1 * np.cos(q1) * 0.13666 / 0.2
        # com of link 2
        xcom2 = self.l1 * np.sin(q1) + self.l2 * np.sin(q1 + q2) * 0.1575 / 0.2
        ycom2 = self.l1 * np.cos(q1) + self.l2 * np.cos(q1 + q2) * 0.1575 / 0.2
        # com of link 3
        xcom3 = self.l1 * np.sin(q1) + self.l2 * np.sin(q1 + q2) + self.l3 * np.sin(q) * 0.1211 / 0.2
        ycom3 = self.l1 * np.cos(q1) + self.l2 * np.cos(q1 + q2) + self.l3 * np.cos(q) * 0.1211 / 0.2
        # com of system
        xcom = (self.m1 * xcom1 + self.m2 * xcom2 + self.m3 * xcom3) / self.ms
        ycom = (self.m1 * ycom1 + self.m2 * ycom2 + self.m3 * ycom3) / self.ms
        
        return xcom, ycom
    
    def set_target(self, target):
        """ Sets target position of end.

        Args:
            target (list): target x and y position
        """
        self.target = target
    
    def f(self, Q):
        """ Provides relationship of joint angles between end position and center of mass.
        Is called by inverse_kinematics method to solve result of desired joint angles.

        Args:
            Q (list): list of joint angles [q1, q2, q3]

        Returns:
            (list): end position and center of mass
        """
        q1, q2, q3 = Q

        return [self.forward_kinematics(q1, q2, q3)[0] - self.target[0],
                self.forward_kinematics(q1, q2, q3)[1] - self.target[1],
                self.get_com(q1, q2, q3)[0]]

    def inverse_kinematics(self, _isdisp=False):
        """ Solves equation 'f = 0' numerically to get desired joint angles. 
        
        Args:
            _isdisp (bool, optional): whether to display IK figure. Defaults to False.

        Returns:
            q1 (double): solution of first joint
            q2 (double): solution of second joint
            q3 (double): solution of third joint
            isclose (bool):  whether all solutions are close
        """
        Q0 = [0.044666205136869204 , 0.06438558925162495 , -0.8212340161520129]  # init value
        Q = fsolve(self.f, Q0)
        Q = adjust_angle(Q)     # q in [-pi, pi)
        q1, q2, q3 = Q
        isclose = np.allclose(self.f(Q), [0, 0, 0])
        # display all information
        for i in range(3):
            if Q[i] >= np.pi:
                Q[i] -= 2 * np.pi
        if _isdisp:
            print('solution: ', Q[0], ',', Q[1], ',', Q[2])
            print('result: ', [self.forward_kinematics(q1, q2, q3)[0],
                               self.forward_kinematics(q1, q2, q3)[1],
                               self.get_com(q1, q2, q3)[0]])
            print('target: ', [*self.target, 0])
            print('isclose: ', isclose)
            plt.figure(figsize=(5, 5))
            self.disp_model(q1, q2, q3)
            plt.show()
        
        return q1, q2, q3, isclose
    
    def disp_model(self, q1, q2, q3):
        """ Displays TIP model according to joint angles.

        Args:
            q1 (double): solution of first joint
            q2 (double): solution of second joint
            q3 (double): solution of third joint
        """
        # plt.figure(figsize=(5, 5))
        # link 1
        _l1x = [0, -self.l1 * np.sin(q1)]
        _l1y = [0, self.l1 * np.cos(q1)]
        # link 2
        _l2x = [-self.l1 * np.sin(q1),
                -self.l1 * np.sin(q1) - self.l2 * np.sin(q1 + q2)]
        _l2y = [self.l1 * np.cos(q1), 
                self.l1 * np.cos(q1) + self.l2 * np.cos(q1 + q2)]
        # link 3
        _l3x = [-self.l1 * np.sin(q1) - self.l2 * np.sin(q1 + q2),
                self.forward_kinematics(q1, q2, q3)[0]]
        _l3y = [self.l1 * np.cos(q1) + self.l2 * np.cos(q1 + q2),
                self.forward_kinematics(q1, q2, q3)[1]]
        # com
        xcom, ycom = self.get_com(q1, q2, q3)
        # disp
        plt.plot(_l1x, _l1y)
        plt.plot(_l2x, _l2y)
        plt.plot(_l3x, _l3y)
        plt.plot(xcom, ycom, 'r*')
        plt.xlim([-0.65, 0.65])
        plt.ylim([0, 1.3])
        plt.xlabel('x (m)')
        plt.ylabel('y (m)')
        plt.title('TIP')
        # plt.show()

def test_kinematics(): 
    """ Tests methods in Model class.
    """
    # test fk and com using data in sire
    # q = 1.9351656252081944
    # q2 = - 0.6519394986580177
    # q3 = 0.8226950126085573
    # q1 = q - q2 - q3
    q1, q2, q3 = 2.0924707110595753, -1.3647087376190954, 0.5886315312364262
    # tip_model = TIPModel()
    tip_model = TIPModel(0.325, 0.2, 0.2, 1.915, 1.469, 1.141)
    print('end: ', tip_model.forward_kinematics(q1, q2, q3))  
    # real end: [-0.04252769537756705, 1.1249834280695845, 1.9351656252081944]
    print('com: ', tip_model.get_com(q1, q2, q3))
    # test ik solution
    tip_model.set_target([0.1, 0.5])
    tip_model.inverse_kinematics(True)

def disp_end_workspace():
    """ Displays workspace of end
    """
    # figure
    plt.figure()
    # model
    tip_model = TIPModel()
    for i in np.arange(-0.5, 0.5, 0.02):      # x
        for j in np.arange(0.0, 1.22, 0.02):  # y
            tip_model.set_target([i, j])
            q1, q2, q3, isclose = tip_model.inverse_kinematics()
            if isclose:
                plt.plot(i, j, 'k.')  # plot reachable point

    plt.xlabel('x (m)')
    plt.ylabel('y (m)')
    plt.title('end workspace')
    plt.show()

def disp_model_video():
    """ Builds a DEMO to display model figures continuously.
    """
    tip_model = TIPModel()
    plt.figure(figsize=(5, 5))
    plt.ion()
    for q3 in np.arange(-np.pi, np.pi, 0.1):
        plt.clf()
        tip_model.disp_model(1.5, 0, q3)
        plt.pause(0.001)

if __name__ == "__main__":

    from momentum import *  

    tip = TIPModel(0.2, 0.2, 0.2, 1.86317, 1.51346, 1.0493)
    tip.set_target([0.15, 0.5])
    q1, q2, q3, _ = tip.inverse_kinematics(True)
    # print(tip.forward_kinematics( 0.5022722,  -1.3681793,   0.64436428))
    print(tip.forward_kinematics(q1, q2, q3))
    print("com:", tip.get_com(q1, q2, q3))
    m = Momentum()
    print("dL:", m.cal_dL([q1, q2, q3]))

    print(4.28099142 - 2 * np.pi)