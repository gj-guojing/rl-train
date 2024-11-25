import time
import mujoco
import mujoco.viewer

# 定义MuJoCo模拟器所需的XML配置字符串
xml = """
<mujoco>
    <compiler autolimits="true"/>

    <option timestep="0.002" integrator="RK4"/>

    <asset>
        <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1=".1 .2 .3" rgb2=".2 .3 .4"/>
        <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance=".2"/>
    </asset>

    <worldbody>
        <geom name="floor" type="plane" size="3 3 .01" material="grid"/>
        <light pos="0 0 3"/>

        <body name="box1" pos="0.0 0 0.5">
            <freejoint/>
            <geom name="box1" type="box" size=".05 .05 .05" pos="0 0 0" density="1000"/>
        </body>

    </worldbody>    
</mujoco>    
"""

# 根据XML字符串创建MjModel对象
m = mujoco.MjModel.from_xml_string(xml)
# 创建MjData对象，用于存储模拟数据
d = mujoco.MjData(m)

# 初始化一个标志，用于控制初始阶段的行为
first = True

# 启动一个被动的图形界面查看器
with mujoco.viewer.launch_passive(m, d) as viewer:
  # 设置自动关闭查看器的时间限制
  start = time.time()
  while viewer.is_running() and time.time() - start < 30:
    # 记录当前步骤开始的时间
    step_start = time.time()
    print(d.xipos)
    # 在模拟开始后的前两秒内对物体施加向上的力
    if time.time() - start > 2:
        mujoco.mj_applyFT(
            m,
            d,
            [0 ,0 , 0.01962],  # 力的大小
            [0,0,0],  # 扭矩（这里不施加）
            d.xipos[0],  # 应用力的位置
            0,  # 物体ID
            d.qfrc_applied,  # 应用力的数组
        )
    else:
        # 清除所有外力
        mujoco.mju_zero(d.qfrc_applied)
        
    # 更新物理模拟状态
    mujoco.mj_step(m, d)
    
    # 同步查看器，更新图形界面显示
    viewer.sync()

    # 简易的时间控制，确保每个模拟步骤与设定的时间步长
    time_until_next_step = m.opt.timestep - (time.time() - step_start)
    if time_until_next_step > 0:
      time.sleep(time_until_next_step)