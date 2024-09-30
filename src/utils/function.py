import numpy as np
import matplotlib.pyplot as plt

def exp_neg_L2(real, des, coef):
    return np.exp(- coef * np.sum((np.array(real) - np.array(des))**2))
    
def exp_neg_L1(real, des, coef):
    return np.exp(- coef * np.sum(abs(np.array(real) - np.array(des))))

def neg_quad(real, des, coef):
    return 1 - coef * np.sum((np.array(real) - np.array(des))**2)

if __name__ == "__main__":

    L2, L1, ii = [], [], []

    for i in range(100):
        real, des, coef = [i / 1000], [0], 1
        L2.append(exp_neg_L2(real, des, coef))
        L1.append(exp_neg_L1(real, des, coef))
        ii.append(i/1000)

    plt.figure()
    plt.plot(ii, L2, 'b')
    plt.plot(ii, L1, 'r')
    plt.show()
