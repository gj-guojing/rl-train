import numpy as np
import random

class InitPosGenerator:
    def __init__(self, dim, lower_pos, upper_pos, step):
        self.dim = dim
        self.lower_pos = lower_pos
        self.upper_pos = [i + 1e-4 for i in upper_pos]
        self.step = step

        # generate init_pos meshgrid
        _grids = [np.arange(lp, up, self.step) for lp, up in zip(self.lower_pos, self.upper_pos)]
        self.init_pos = np.round(np.array(np.meshgrid(*_grids)).T.reshape(-1, self.dim), 3).tolist()

    def get_init_pos(self):
        if len(self.init_pos) > 0:
            return random.choice(self.init_pos)
        else:
            print("left 0 init positions, return random init position")
            return np.random.uniform(self.lower_pos, self.upper_pos).tolist()

    def del_init_pos(self, pos):
        try:
            self.init_pos.remove(pos)
            print(f"{pos} is deleted, left {len(self.init_pos)} init positions")
        except:
            print("no init position!")

if __name__ == "__main__":
    generator = InitPosGenerator(3, lower_pos=[-0.15, -0.02, -0.02], upper_pos=[0.15, 0.02, 0.02], step=0.01)
    print(len(generator.init_pos))
    # print(generator.init_pos)   
    # for i in range(len(generator.init_pos) + 10): 
    #     generator.del_init_pos(generator.get_init_pos())

