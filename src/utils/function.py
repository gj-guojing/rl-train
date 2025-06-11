import numpy as np
import matplotlib.pyplot as plt

def exp_neg_L2(real, des, coef):
    return np.exp(- coef * np.sum((np.array(real) - np.array(des))**2))
    
def exp_neg_L1(real, des, coef):
    return np.exp(- coef * np.sum(abs(np.array(real) - np.array(des))))

def neg_quad(real, des, coef):
    return - coef * np.sum((np.array(real) - np.array(des))**2)

def full_action(passive_index, action):
    if passive_index == 0:
        return [0, *action]
    if passive_index == 1:
        return [action[0], 0, action[1]]

if __name__ == "__main__":

    L2, L1, ii = [], [], []

    for i in range(300):
        real, des, coef = [i], [0], 0.0001
        L2.append(exp_neg_L2(real, des, coef))
        L1.append(exp_neg_L1(real, des, 0.01))
        ii.append(real)

    plt.figure()
    plt.plot(ii, L2, 'b')
    plt.plot(ii, L1, 'r')
    plt.show()
