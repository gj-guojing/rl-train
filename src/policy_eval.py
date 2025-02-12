import torch
import numpy as np

# 假设 MLP 模型已经定义，并且训练好了
class MLP(torch.nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(8, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 2)  # 输出是2维（动作）
        )
    
    def forward(self, x):
        return self.network(x)

# 加载训练好的模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP().to(device)  # 将模型移到GPU或CPU

# 加载保存的模型权重
model.load_state_dict(torch.load('model_state_dict.pth'))
model.eval()  # 设置为评估模式

# 假设你的自定义输入是8维的
state = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
policys = ['0210_target_point_0.1_0.5_2', '0211_target_point_-0.1_0.5_no', '0210_target_point_0.2_0.4_integral', '0210_target_point_-0.2_0.4_integral', '0212_target_point_0_0.6']
targets = [[0.1, 0.5], [-0.1, 0.5], [0.2, 0.4], [-0.2, 0.4], [0, 0.6]]
i = 3
policy = torch.jit.load('./saves/traced_actor/' + policys[i] + '_traced.pt')
target = targets[i]

custom_input = np.array([*state, *target], dtype=np.float32)

# 转换为PyTorch张量并将其移到合适的设备
custom_input_tensor = torch.tensor(custom_input).unsqueeze(0).to(device)  # unsqueeze(0) 增加批次维度

# 前向传播，获取模型的预测
with torch.no_grad():  # 不计算梯度
    predicted_action = model(custom_input_tensor)

# 打印输出的预测动作
print([*state, *target],'predicted action:', predicted_action)  # 如果在GPU上运行，需转回CPU再转为numpy
print(state, 'real action:', policy(torch.from_numpy(state.reshape(1,-1))).numpy()[0])