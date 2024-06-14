import mujoco
import mujoco.viewer

path = "./model/nabo_spherefoot.xml"
m = mujoco.MjModel.from_xml_path(path)
d = mujoco.MjData(m)
viewer = mujoco.viewer.launch_passive(m, d)

# with mujoco.viewer.launch_passive(m, d) as viewer:
# 	while viewer.is_running():
# 		mujoco.mj_step(m, d)
# 		viewer.sync()
# 		qpos = d.qpos[:]
# 		qvel = d.qvel[:]
# 		print("qpos:", qpos, "\rqvel:", qvel[:])
# 		d.qfrc_applied[:] = 5
while True:
    mujoco.mj_step(m, d)
    viewer.sync()