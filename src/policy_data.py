import numpy as np
import torch as th

# 假设共N条数据，每个末端位置生成M条

policys = ['0210_target_point_0.1_0.5_2', '0211_target_point_-0.1_0.5_no', '0210_target_point_0.2_0.4_integral', '0210_target_point_-0.2_0.4_integral', '0212_target_point_0_0.6']
targets = [[0.1, 0.5], [-0.1, 0.5], [0.2, 0.4], [-0.2, 0.4], [0, 0.6]]

p_range = np.linspace(-1.5, 1.5, 10) 
v_range = np.linspace(-10, 10, 5)

data = []
cnt = 0
# 遍历所有状态空间和末端位置
for i in range(5):
    policy = th.jit.load('./saves/traced_actor/' + policys[i] + '_traced.pt')
    target = targets[i]
    for s1 in p_range:
        for s2 in p_range:
            for s3 in p_range:
                for s4 in v_range:
                    for s5 in v_range:
                        for s6 in v_range:
                            state = np.array([s1, s2, s3, s4, s5, s6])
                            action = policy(th.from_numpy(state.reshape(1,-1))).numpy()[0]
                            data_point = np.hstack([i, state, target, action])
                            data.append(data_point)
                            cnt += 1
                            print(cnt)

np.savez_compressed('generated_data.npz', data=np.array(data))