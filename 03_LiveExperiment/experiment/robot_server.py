"""robot_server.py -- drives the Kinova Gen3 for run_experiment.py --robot kinova.

Runs in its own Python environment (..\\.venv_robot): Kinova's Python API (kortex_api 2.6) needs protobuf 3.x,
while the Neon glasses library in the main environment needs protobuf 7. The arm itself is in kinova_arm.py.

One-time setup (README.md, robot section):
  1. Network: plug the arm into this PC's second Ethernet port ("Ethernet 2") and give that port the fixed
     address 192.168.1.11, mask 255.255.255.0 (the arm is 192.168.1.10 by default; another arm address:
     --ip, or the KINOVA_IP environment variable).
  2. Tasks: record each task by hand guiding with robot_teach.py (robot_tasks/<Task>.json), or record a Web App
     SEQUENCE named after it (Clock, Bottle, Fan, Plant, Wave). A recording wins over a sequence. After every
     task the arm returns Home: the pose saved with robot_teach.py sethome, else the Web App action "Home".
  3. Environment: setup_robot_env.ps1 makes ..\\.venv_robot (protobuf 3.20.3 + kortex_api 2.6.0).

Use (from the experiment folder):
  ..\\.venv_robot\\Scripts\\python.exe robot_server.py --list          what the arm knows (tasks, sequences, actions)
  ..\\.venv_robot\\Scripts\\python.exe robot_server.py --run Clock     run one task, then Home (a test)
  ..\\.venv_robot\\Scripts\\python.exe robot_server.py                 serve run_experiment.py (leave it running)
  ..\\.venv_robot\\Scripts\\python.exe robot_server.py --fake          no arm: answers like one (testing)

Protocol (JSON lines on 127.0.0.1:9999, one client at a time):
  {"op":"ping"}                 -> {"event":"pong","connected":true,"msg":...}
  {"op":"execute","task":"Clock"} -> {"event":"started",...}, later {"event":"done","s":...} or {"event":"error","msg":...}
  {"op":"stop"}                 -> the arm stops now -> {"event":"stopped"}
An execution plays the task (its recording, else its sequence or an action of that name), then goes Home.
While it runs, further execute requests are refused: once the arm acts it completes the task (the person is ignored
until it is home).
"""
from __future__ import annotations

import argparse
import json
import socket
import threading
import time

from kinova_arm import DEFAULT_IP, TASK_DIR, TASKS, Arm, task_file


class FakeArm:
    """No arm: executions take --fake-s seconds; for testing the chain without the robot."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self._abort = threading.Event()

    def describe(self) -> str:
        return f"FAKE arm (no robot): each execution takes {self.seconds:.0f} s"

    def execute(self, task: str):
        self._abort.clear()
        if self._abort.wait(self.seconds):
            raise RuntimeError("stopped")

    def stop(self):
        self._abort.set()

    def close(self):
        pass


def serve(arm, port: int):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    srv.settimeout(0.5)                     # on Windows, Ctrl+C reaches Python only between accept() calls
    print(f"[robot] {arm.describe()}", flush=True)
    print(f"[robot] waiting for run_experiment.py on 127.0.0.1:{port}  (Ctrl+C to quit)", flush=True)
    busy = threading.Lock()                 # one arm: one execution at a time, whichever session asks
    current = {"conn": None}
    while True:
        try:
            conn, _ = srv.accept()          # the accepted socket is blocking again (socket.accept)
        except socket.timeout:
            continue
        old, current["conn"] = current["conn"], conn
        if old is not None:                 # a new session takes over from a stale one
            try:
                old.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        print("[robot] run_experiment.py connected", flush=True)
        threading.Thread(target=handle, args=(arm, conn, busy), name="session", daemon=True).start()


def handle(arm, conn, busy):
    """One run_experiment.py session."""
    wlock = threading.Lock()

    def send(msg, conn=conn):
        with wlock:
            try:
                conn.sendall((json.dumps(msg) + "\n").encode("utf-8"))
            except OSError:
                pass

    def work(task):
        t0 = time.perf_counter()
        send({"event": "started", "task": task})
        print(f"[robot] executing {task} ...", flush=True)
        try:
            arm.execute(task)
            msg = {"event": "done", "task": task, "s": round(time.perf_counter() - t0, 2)}
            print(f"[robot] {task} done, home ({time.perf_counter() - t0:.1f} s)", flush=True)
        except Exception as e:
            msg = {"event": "error", "task": task, "msg": f"{type(e).__name__}: {e}"}
            print(f"[robot] {task} FAILED: {e}  (bring the arm home: robot_teach.py home)", flush=True)
        busy.release()                  # free BEFORE reporting: the next trial may ask at once
        send(msg)

    try:
        with conn, conn.makefile("r", encoding="utf-8") as rf:
            for line in rf:
                try:
                    req = json.loads(line)
                except ValueError:
                    continue
                op = req.get("op")
                if op == "ping":
                    send({"event": "pong", "connected": True, "msg": arm.describe()})
                elif op == "execute":
                    if not busy.acquire(blocking=False):
                        send({"event": "refused", "task": req.get("task"),
                              "msg": "busy: the arm is completing a task"})
                        continue
                    threading.Thread(target=work, args=(str(req.get("task")),), daemon=True).start()
                elif op == "stop":
                    try:
                        arm.stop()
                    except Exception as e:
                        print(f"[robot] stop failed: {e}", flush=True)
                    send({"event": "stopped"})
                    print("[robot] STOP", flush=True)
    except OSError:                     # run_experiment.py closed the connection abruptly, or was replaced
        pass
    print("[robot] run_experiment.py disconnected", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default=DEFAULT_IP, help="the arm's address (default 192.168.1.10, or KINOVA_IP)")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="admin")
    ap.add_argument("--port", type=int, default=9999, help="local port run_experiment.py connects to")
    ap.add_argument("--home", default="Home", help="name of the action that brings the arm home")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed of recorded tasks (0.5 = half speed)")
    ap.add_argument("--fast", type=float, default=None, metavar="DEG_S",
                    help="re-time recorded tasks as fast as this peak joint speed allows (see robot_teach.py)")
    ap.add_argument("--accel", type=float, default=120.0, metavar="DEG_S2", help="with --fast: joint acceleration")
    ap.add_argument("--raise-limits", action="store_true",
                    help="with --fast: raise the arm's joint-trajectory soft limits while the server runs "
                         "(restored when it quits)")
    ap.add_argument("--list", action="store_true", help="list the arm's tasks, sequences and actions, then quit")
    ap.add_argument("--run", default=None, help="run one task (or any sequence/action name), then Home, then quit")
    ap.add_argument("--fake", action="store_true", help="no arm: executions are timers (testing)")
    ap.add_argument("--fake-s", type=float, default=15.0)
    a = ap.parse_args()

    if a.fake:
        arm = FakeArm(a.fake_s)
    else:
        try:
            arm = Arm(a.ip, a.user, a.password, home=a.home)
        except ModuleNotFoundError as e:
            raise SystemExit(f"[robot] {e}: run robot_server.py with ..\\.venv_robot\\Scripts\\python.exe "
                             "(setup_robot_env.ps1 makes it)")
        except Exception as e:
            raise SystemExit(f"[robot] cannot reach the arm at {a.ip}: {type(e).__name__}: {e}\n"
                             "  Is it on, plugged into Ethernet 2, and is Ethernet 2 set to 192.168.1.11 / "
                             "255.255.255.0?  (Test-NetConnection 192.168.1.10 -Port 10000)")
        arm.speed, arm.fast, arm.accel = a.speed, a.fast, a.accel
    restore = None
    try:
        if a.raise_limits and a.fast and not isinstance(arm, FakeArm) and not a.list:
            restore = arm.raise_trajectory_limits(a.fast, a.accel)
        if a.list:
            if isinstance(arm, FakeArm):
                print(arm.describe())
                return
            seqs, acts = arm.catalog()
            print(f"recorded  ({TASK_DIR.name}): {', '.join(t for t in TASKS if task_file(t)) or 'none'}")
            print(f"sequences ({len(seqs)}): {', '.join(sorted(seqs)) or 'none'}")
            print(f"actions   ({len(acts)}): {', '.join(sorted(acts)) or 'none'}")
            print(arm.describe())
        elif a.run:
            t0 = time.perf_counter()
            print(f"[robot] running {a.run}, then {a.home} ...", flush=True)
            arm.execute(a.run)
            print(f"[robot] done in {time.perf_counter() - t0:.1f} s", flush=True)
        else:
            serve(arm, a.port)
    except KeyboardInterrupt:
        try:
            arm.stop()
        except Exception:
            pass
        print("\n[robot] quit", flush=True)
    finally:
        if restore is not None:
            restore()
        arm.close()


if __name__ == "__main__":
    main()
