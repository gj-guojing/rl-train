import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim

class CustomDataset(Dataset):
    def __init__(self, filepath):
        # 加载npz文件
        data = np.load(filepath)
        print(data['data'])
        self.data = torch.tensor(data['data'], dtype=torch.float32)  # 假设你保存了一个名为'data'的数组

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        state = row[1:9]  # 假设数据的1到8列是状态
        action = row[9:11]  # 动作为第9到第10列
        return state, action

# 加载数据
dataset = CustomDataset('generated_data.npz')
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(8, 128),  # 输入是8维（6维状态 + 2维末端位置）
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)  # 输出是2维（动作）
        )
    
    def forward(self, x):
        return self.network(x)

# 确保设备检查
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = MLP().to(device)  # 将模型移到相应的设备

# 使用Adam优化器
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 使用MSELoss作为损失函数
loss_fn = nn.MSELoss()

# 训练过程
num_epochs = 1000  # 假设训练10个epoch
for epoch in range(num_epochs):
    model.train()  # 进入训练模式
    
    total_loss = 0
    for states, actions in dataloader:
        # 将数据移动到GPU（如果使用的话）
        states, actions = states.to(device), actions.to(device)
        
        # 前向传播
        predictions = model(states)
        
        # 计算损失
        loss = loss_fn(predictions, actions)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss / len(dataloader)}')

# 保存模型的state_dict
torch.save(model.state_dict(), 'model_state_dict.pth')
