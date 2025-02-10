# import
import pandas as pd
import matplotlib.pyplot as plt
import os

def get_mean_epi_rew(input, interval=50):
    output = []
    for i in range(len(input)):
        output.append(sum(input[max(0, i+1-interval):i+1]) / min(i+1, interval))
    return output

class Recorder:
    def __init__(self):
        self.epi_info = []
        
        self.cnt = 0
    
    def record(self, epi_len, epi_rew, max_epi_len):
        """ Records episode length and episode reward.

        Args:
            epi_len (int): episode length
            epi_rew (double): episode reward
        """
        if epi_len == max_epi_len:
            self.cnt += 1
        else:
            self.cnt = 0
        self.epi_info.append([epi_len, epi_rew])
        self.disp_single(epi_len, epi_rew)

    def disp_single(self, epi_len, epi_rew):
        print(f"epi_len: {epi_len}, epi_reward: {epi_rew}")
    
    def disp_all(self):
        for i in range(len(self.epi_info)):
            print(f"\n---------------episode: {i + 1}---------------")
            self.disp_single(self.epi_info[i][0], self.epi_info[i][1])

    def load_csv(self, csv_path):
        self.epi_info = pd.read_csv(f"{csv_path}.csv").values.tolist()
        df = pd.DataFrame(self.epi_info, columns=['Episode Length', 'Episode Reward'])
        print(df['Episode Length'].to_list())

    def save_csv(self, task_name):
        df = pd.DataFrame(self.epi_info, columns=['Episode Length', 'Episode Reward'])
        df.index = df.index + 1  # start index from 1
        df.to_csv(f"{task_name}.csv", index=False)

    def save_png(self, task_name):
        if os.name == "nt":
            plt.rcParams["font.family"] = "Times New Roman"
        plt.rcParams['font.size'] = 20
        df = pd.DataFrame(self.epi_info, columns=['Episode Length', 'Episode Reward'])
        df.index = df.index + 1  # start index from 1
        fig, ax1 = plt.subplots()
        ax1.set_xlabel('Episode')
        
        # plot episode length
        blue = 'tab:blue'
        # ax1.set_ylabel('Episode Length', color=blue)
        # ax1.plot(df.index, df['Episode Length'].tolist(), color=blue, linestyle='dotted')
        # ax1.plot(df.index, get_mean_epi_rew(df['Episode Length'].tolist()), color=blue, linestyle='--')
        ax1.set_ylabel('Episode Reward', color=blue)
        ax1.plot(df.index, df['Episode Reward'].tolist(), color=blue)
        ax1.tick_params(axis='y', labelcolor=blue)
        # ax1.set_ylim([0, 1000])

        # plot episode reward
        ax2 = ax1.twinx()  
        red = 'tab:red'
        ax2.set_ylabel('Average Episode Reward', color=red)
        # ax2.plot(df.index, df['Episode Reward'].tolist(), color=red)
        ax2.plot(df.index, get_mean_epi_rew(df['Episode Reward'].tolist()), color=red, linestyle='--')
        ax2.tick_params(axis='y', labelcolor=red)
        # ax2.set_ylim([0, 1000])

        # ensure x-axis ticks are integers and suitably spaced
        # ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

        # save and show
        fig.tight_layout()
        plt.savefig(f"{task_name}.png")
        plt.show()

    def save_all(self, task_name):
        # self.disp_all()
        self.save_csv(task_name)
        self.save_png(task_name)

if __name__ == "__main__":
    recorder = Recorder()
    recorder.load_csv("./saves/epi/010523_tip_new")
    # import random
    # for i in range(100):
    #     recorder.record(i*(0.8+0.2*random.random()), i*(0.8+0.2*random.random())**(0.8+0.2*random.random()))
    recorder.save_png("./training_results")