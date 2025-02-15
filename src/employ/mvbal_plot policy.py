import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

# 指定目录
directory_path = 'employ'

# 获取目录下所有符合条件的文件
file_name = 'mvbaltapa_2025-02-13--22-46-38'
files = glob.glob(os.path.join(directory_path, file_name + '.txt'))
print(files)

# 找到最新的文件
latest_file = max(files, key=os.path.getmtime)

# count	q1	q2	q3	qd1	qd2	qd3	x	y	theta	qdd1	qdd2	qdd3	trq2	trq3	trq2_act	trq3_act	
print("Plot newest mvbal raw data: ", latest_file)
print(latest_file)

# 读取数据
data = pd.read_csv(latest_file, delimiter='\t')

start_row = 0
end_row = 1000

plt.figure(figsize=(20, 10))  # 改变整体大图的大小

plt.subplot(2, 3, 1)  # 将图像放置在2x3的矩阵中的第一个位置
plt.plot(data['q1'][start_row:end_row], label='q1')
plt.plot(data['q2'][start_row:end_row], label='q2')
plt.plot(data['q3'][start_row:end_row], label='q3')
plt.title('Position Data Curves')  # 每个小图的标题
plt.xlabel('Count')
plt.ylabel('Position : rad')
plt.legend()

plt.subplot(2, 3, 2)  # 将图像放置在2x3的矩阵中的第二个位置
plt.plot(data['qd1'][start_row:end_row], label='qd1')
plt.plot(data['qd2'][start_row:end_row], label='qd2')
plt.plot(data['qd3'][start_row:end_row], label='qd3')
plt.title('Velocity Data Curves')
plt.xlabel('Count')
plt.ylabel('Velicity : rad/s')
plt.legend()

plt.subplot(2, 3, 3)  # 将图像放置在2x3的矩阵中的第三个位置
plt.plot(data['qdd1'][start_row:end_row], label='qdd1')
plt.plot(data['qdd2'][start_row:end_row], label='qdd2')
plt.plot(data['qdd3'][start_row:end_row], label='qdd3')
plt.title('Acceleration Data Curves')
plt.xlabel('Count')
plt.ylabel('Acceleration : rad/s^2')
plt.legend()

plt.subplot(2, 3, 5)  # 将图像放置在2x3的矩阵中的第四个位置
# plt.plot(data['t2'][start_row:end_row], label='t2')
# plt.plot(data['t3'][start_row:end_row], label='t3')
plt.plot(data['t2_cmd'][start_row:end_row], label='t2_cmd')
plt.plot(data['t2_m'][start_row:end_row], label='t2_m')
plt.title('Torque Command Data Curves')
plt.xlabel('Count')
plt.ylabel('Torque : N.m')
plt.legend()

plt.subplot(2, 3, 6)  # 将图像放置在2x3的矩阵中的第四个位置
# plt.plot(data['t2'][start_row:end_row], label='t2')
# plt.plot(data['t3'][start_row:end_row], label='t3')
plt.plot(data['t3_m'][start_row:end_row], label='t3_m')
plt.plot(data['t3_cmd'][start_row:end_row], label='t3_cmd')
plt.title('Torque Real Data Curves')
plt.xlabel('Count')
plt.ylabel('Torque : N.m')
plt.legend()



plt.tight_layout()  # 调整子图的布局，避免重叠

# 获取当前.py文件所在的目录
current_directory = os.path.dirname(__file__)
# 构建保存文件的完整路径
save_path = os.path.join(current_directory, file_name + '.png')

plt.savefig(save_path)  # 保存整个大图为.png格式
plt.show()
