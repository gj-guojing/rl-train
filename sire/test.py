## test file without gym env

# import
from utils.utils import cmd, success_callback
from utils.send_command import RobotSocket
import websocket as ws

if __name__ == "__main__":

    websocket = ws.WebSocket()
    websocket.connect("ws://127.0.0.1:5867")
    rws = RobotSocket(websocket)
    a = [1,1]
    s = 25

    for i in range(10):
        obs = rws.sendCmd(cmd(a, s), success_callback)
    websocket.close()
