"""robot.py -- the arm as run_experiment.py sees it: execute a task, wait until it is done, stop.

Two drivers with the same interface:

  SimRobot       no arm: an execution takes --sim-robot-s seconds (rehearsals, and the protocol without the arm)
  KinovaClient   the Kinova Gen3, through robot_server.py, which runs in its own Python environment (.venv_robot)
                 because Kinova's Python API needs protobuf 3.x and the Neon glasses library needs protobuf 7

    r = make_robot("sim")            # or make_robot("kinova", port=9999)
    r.connect()
    r.execute("Clock")               # returns at once; the arm runs the recorded trajectory, then goes home
    r.done.wait()                    # set when the arm is back home, or when the execution failed (r.error)
    r.stop()                         # stop the arm now

The decision of WHEN to execute is not made here: run_experiment.py executes the task of the first ACT that the
decoder's cause-aware policy logs in a trial (windows.csv, column robot_cause_aware), and ignores the person until
the arm is home again.
"""
from __future__ import annotations

import json
import socket
import threading
import time


class SimRobot:
    """No arm: an execution is a timer, so the protocol runs exactly as with the arm."""

    name = "simulated arm"

    def __init__(self, duration_s: float = 20.0):
        self.duration_s = duration_s
        self.done = threading.Event()
        self.done.set()
        self.task = None
        self.error = None
        self.t_start = self.t_done = None
        self._abort = threading.Event()

    def connect(self) -> str:
        return f"simulated arm: every execution takes {self.duration_s:.0f} s"

    @property
    def busy(self) -> bool:
        return not self.done.is_set()

    def execute(self, task: str) -> None:
        if self.busy:
            return
        self.task, self.error, self.t_done = task, None, None
        self.done.clear()
        self._abort.clear()
        self.t_start = time.perf_counter()

        def run():
            if self._abort.wait(self.duration_s):
                self.error = "stopped"
            self.t_done = time.perf_counter()
            self.done.set()
        threading.Thread(target=run, name="sim-robot", daemon=True).start()

    def stop(self) -> None:
        self._abort.set()

    def close(self) -> None:
        self.stop()


class KinovaClient:
    """The Kinova Gen3 through robot_server.py (JSON lines over a local TCP socket)."""

    name = "Kinova Gen3"

    def __init__(self, host: str = "127.0.0.1", port: int = 9999):
        self.host, self.port = host, port
        self.done = threading.Event()
        self.done.set()
        self.task = None
        self.error = None
        self.t_start = self.t_done = None
        self.sock = None
        self.lock = threading.Lock()
        self.info = ""

    def connect(self) -> str:
        try:
            self.sock = socket.create_connection((self.host, self.port), timeout=5)
        except OSError as e:
            raise RuntimeError(f"robot_server.py is not running on {self.host}:{self.port} ({e}). Start it first "
                               "(README.md, robot section).") from e
        self._rf = self.sock.makefile("r", encoding="utf-8")
        self._send({"op": "ping"})
        try:
            reply = json.loads(self._rf.readline() or "{}")       # still under the 5 s connect timeout
        except (OSError, ValueError) as e:
            raise RuntimeError(f"robot_server.py did not answer ({e}); restart it") from e
        self.sock.settimeout(None)
        if not reply.get("connected"):
            raise RuntimeError(f"robot_server.py answered but has no arm: {reply.get('msg', reply)}")
        self.info = reply.get("msg", "")
        threading.Thread(target=self._listen, name="kinova-events", daemon=True).start()
        return f"Kinova Gen3 via robot_server.py: {self.info}"

    def _send(self, msg: dict) -> bool:
        try:
            with self.lock:
                self.sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))
            return True
        except OSError as e:
            self.error = f"lost robot_server.py ({e})"
            self.done.set()
            return False

    def _listen(self) -> None:
        try:
            for line in self._rf:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                kind = ev.get("event")
                if kind == "started":
                    self.t_start = self.t_start or time.perf_counter()
                elif kind in ("done", "error", "refused"):   # refused: the arm was still busy (never wait forever)
                    self.error = ev.get("msg") if kind != "done" else None
                    self.t_done = time.perf_counter()
                    self.done.set()
        except OSError:
            pass
        if self.busy:                                        # the server went away during an execution
            self.error = "robot_server.py closed the connection"
            self.done.set()

    @property
    def busy(self) -> bool:
        return not self.done.is_set()

    def execute(self, task: str) -> None:
        if self.busy:
            return
        self.task, self.error, self.t_done = task, None, None
        self.t_start = time.perf_counter()
        self.done.clear()
        self._send({"op": "execute", "task": task})

    def stop(self) -> None:
        if self.sock is not None:
            self._send({"op": "stop"})

    def close(self) -> None:
        """Really close: the file wrapper keeps the socket open otherwise, and the server would wait on it."""
        if self.sock is None:
            return
        for f in (lambda: self.sock.shutdown(socket.SHUT_RDWR), self._rf.close, self.sock.close):
            try:
                f()
            except OSError:
                pass


def make_robot(kind: str, sim_s: float = 20.0, port: int = 9999):
    if kind == "sim":
        return SimRobot(sim_s)
    if kind == "kinova":
        return KinovaClient(port=port)
    raise ValueError(f"unknown robot {kind!r} (sim or kinova)")
