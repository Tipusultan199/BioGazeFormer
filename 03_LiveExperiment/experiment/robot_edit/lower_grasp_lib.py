"""ReadOnlyArm from lower_grasp.py, importable."""
import copy
import math
import sys
import time
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # experiment/ (kinova_arm.py)
import kinova_arm as K  # noqa: E402

FULL_CM, EASE_CM = 3.0, 12.0
LIMITS = {1: 128.9, 2: 147.8, 4: 120.3}          # Gen3 6 DOF limited joints (0-based 1, 2, 4 = joints 2, 3, 5)


class ReadOnlyArm(K.Arm):
    """Connects like Arm, but sends no ClearFaults and no servoing mode: kinematics and validation only."""

    def __init__(self, ip=K.DEFAULT_IP, user="admin", password="admin"):
        from kortex_api.RouterClient import RouterClient
        from kortex_api.SessionManager import SessionManager
        from kortex_api.TCPTransport import TCPTransport
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
        from kortex_api.autogen.messages import Base_pb2, Common_pb2, Session_pb2
        self.B, self.Common, self.ip, self.home, self.timeout_s = Base_pb2, Common_pb2, ip, "Home", 120.0
        self.speed, self.fast, self.accel = 1.0, None, 120.0
        self.transport = TCPTransport()
        self.router = RouterClient(self.transport, lambda e: print(f"[arm] router error: {e}", flush=True))
        self.transport.connect(ip, 10000)
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = user, password
        info.session_inactivity_timeout, info.connection_inactivity_timeout = 60000, 2000
        self.sessions = SessionManager(self.router)
        self.sessions.CreateSession(info)
        self.base, self.cyclic = BaseClient(self.router), BaseCyclicClient(self.router)
        self.n_joints = self.base.GetActuatorCount().count
        self.traj_vmax, self.traj_amax = self.trajectory_limits()

    @staticmethod
    def _retry(call, arg, tries=5):
        """The arm's kinematics service fails a request now and then (2026-10-19: ERROR_INTERNAL /
        METHOD_FAILED once in a few hundred); asking again works."""
        for k in range(tries):
            try:
                return call(arg)
            except Exception:
                if k == tries - 1:
                    raise
                time.sleep(0.2)

    def fk(self, q):
        ja = self.B.JointAngles()
        for j, v in enumerate(q):
            a = ja.joint_angles.add()
            a.joint_identifier, a.value = j, float(v)
        p = self._retry(self.base.ComputeForwardKinematics, ja)
        return [p.x, p.y, p.z, p.theta_x, p.theta_y, p.theta_z]

    def ik(self, pose, guess):
        d = self.B.IKData()
        c = d.cartesian_pose
        c.x, c.y, c.z, c.theta_x, c.theta_y, c.theta_z = [float(v) for v in pose]
        for j, v in enumerate(guess):
            a = d.guess.joint_angles.add()
            a.joint_identifier, a.value = j, float(v)
        return [a.value % 360.0 for a in self._retry(self.base.ComputeInverseKinematics, d).joint_angles]


