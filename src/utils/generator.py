import numpy as np
import random

class InitPosGenerator:
    def __init__(self, dim, lower_pos, upper_pos, step):
        self.dim = dim
        self.lower_pos = lower_pos
        self.upper_pos = upper_pos
        self.step = step

        # generate init_pos meshgrid
        _grids = [np.arange(lp, up, self.step) for lp, up in zip(self.lower_pos, self.upper_pos)]
        self.init_pos = np.array(np.meshgrid(*_grids)).T.reshape(-1, self.dim).tolist()

    def get_init_pos(self):
        return random.choice(self.init_pos)

    def del_init_pos(self, pos):
        try:
            self.init_pos.remove(pos)
        except:
            print("no init position")

if __name__ == "__main__":
    generator = InitPosGenerator(3, [0, -0.01, -0.01], [0.1, 0.01, 0.01], 0.01)
    print(len(generator.init_pos))
    print(generator.init_pos)    
    print(generator.get_init_pos())
    generator.del_init_pos([0,0,0])
    print(len(generator.init_pos))

