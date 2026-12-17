"""preflight.py -- read-only checks before a live session.

    ..\\.venv\\Scripts\\python.exe preflight.py --phone <PHONE_IP> --name P01
    ..\\.venv\\Scripts\\python.exe preflight.py --phone <PHONE_IP> --name P01 --part noEEG     the part without EEG

It changes nothing and starts nothing: no trial, no arm session, no recording, no session folder. Run it when the
sensors and the arm are switched on, before window 1, and again once the sensors are on the participant (check 5
then tells you whether the EEG has scalp contact and whether the EMG electrodes are on the skin). Every line says
OK, or CHECK with what to do.

  1. nothing of an earlier session still runs, and the ports 9998 / 9999 / 8770 are free; NIC2 (the EEG software)
     is open exactly once;
  2. the decoder loads as live_session.py starts it: the preprocessing notebooks and the V4 models (folds 1-3);
     about 10 s;
  3. the arm: the five tasks and Home are on disk, the PC has 192.168.1.11 on the arm's network, the arm answers at
     192.168.1.10:10000 (a network test only; `..\\.venv_robot\\Scripts\\python.exe robot_server.py --list` is
     the full check);
  4. the phone: the Companion app answers, the glasses are plugged in, battery and free storage, no recording running;
     6 s of the glasses' gaze and IMU streams;
  5. iMotions Event Forwarding (127.0.0.1:8088): EEG and EMG samples per second, whether the 8 EEG channels look like
     scalp contact (no contact = all channels the same), EMG saturation;
  6. the plan of --name (new, or how far it got) and free disk space.

Options: --seconds S (how long to listen to iMotions, default 6), --no-decoder (skip check 2), --part noEEG (the EEG
is not needed: its checks only inform).
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import os
import shutil
import socket
import sys
import time
from pathlib import Path

PIPE = Path(__file__).resolve().parent
ROOT = PIPE.parent                              # the repository root (.venv, .venv_robot, preprocessing/)
LIVE = PIPE.parent / "Live"
ARM_IP = os.environ.get("KINOVA_IP", "192.168.1.10")
PC_ARM_IP = "192.168.1.11"
IMOTIONS_CONFIG = Path(r"C:\ProgramData\iMotions\Lab_XG\AttentionTool.exe.config")
SESSION_SCRIPTS = ("live_session.py", "run_trial.py", "realtime_intent.py", "realtime_app.py", "run_experiment.py",
                   "robot_server.py", "robot_teach.py", "dashboard.py", "run_session.py", "realtime_simulate.py")
PORTS = {9998: "live_session.py control port", 9999: "robot_server.py", 8770: "the dashboard"}
TASKS = ("Clock", "Bottle", "Fan", "Plant", "Wave")

os.system("")                                   # turn on ANSI colours in a Windows console
GREEN, RED, YELLOW, DIM, BOLD, RESET = "\033[92m", "\033[91m", "\033[93m", "\033[2m", "\033[1m", "\033[0m"
problems: list = []


def ok(text: str) -> None:
    print(f"{GREEN}  OK     {RESET}{text}", flush=True)


def check(text: str, fix: str = "") -> None:
    problems.append(text)
    print(f"{RED}  CHECK  {text}{RESET}" + (f"\n         {YELLOW}-> {fix}{RESET}" if fix else ""), flush=True)


def note(text: str) -> None:
    print(f"{DIM}         {text}{RESET}", flush=True)


def head(text: str) -> None:
    print(f"\n{BOLD}{text}{RESET}", flush=True)


# ---------------------------------------------------------------- 1. old processes and ports
def check_processes() -> bool:
    """True when nothing of a session runs (then the iMotions capture of check 5 is safe)."""
    import psutil
    head("1. Earlier sessions and ports")
    me, venv = os.getpid(), str(ROOT / ".venv").lower()
    found = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "exe", "create_time"]):
        try:
            if p.info["pid"] == me or "python" not in (p.info["name"] or "").lower():
                continue
            cmd = " ".join(p.info["cmdline"] or [])
            script = next((s for s in SESSION_SCRIPTS if s in cmd), None)
            if script is None and "multiprocessing" in cmd and venv in (p.info["exe"] or "").lower():
                script = "a decoder stream worker (multiprocessing child of the project .venv)"
            if script:
                found.append((p.info["pid"], script, time.strftime("%m-%d %H:%M", time.localtime(p.info["create_time"]))))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if found:
        for pid, script, started in found:
            check(f"still running: {script} (PID {pid}, started {started})",
                  "end it in its window (q, or Ctrl+C); an old decoder or stream worker also takes the iMotions data")
    else:
        ok("no live_session / run_trial / decoder / robot_server / dashboard process is running")
    busy = {}
    try:
        for c in psutil.net_connections(kind="tcp"):
            if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port in PORTS:
                busy[c.laddr.port] = c.pid
    except (psutil.AccessDenied, OSError):
        for port in PORTS:                       # fall back to a bind test
            with socket.socket() as s:
                try:
                    s.bind(("127.0.0.1", port))
                except OSError:
                    busy[port] = None
    for port, what in PORTS.items():
        if port in busy:
            check(f"port {port} ({what}) is in use (PID {busy[port]})", "close that program, or use another port")
        else:
            ok(f"port {port} is free ({what})")
    return not found and not busy


def check_nic2(need_eeg: bool) -> None:
    """NIC2 open exactly once. On 2026-11-19 a copy from 11-13 was still open (minimized) and a second one was
    started that morning: iMotions read the old one, so a cap connected in the new one would not have reached it."""
    import psutil
    nic = []
    for p in psutil.process_iter(["pid", "name", "create_time"]):
        with contextlib.suppress(psutil.Error):
            if (p.info["name"] or "").lower() == "nic2.exe":
                nic.append(p.info["create_time"])
    if not need_eeg:
        if nic:
            note(f"NIC2 is open ({len(nic)}x); it is not needed without EEG")
        return
    when = ", ".join(time.strftime("%m-%d %H:%M", time.localtime(t)) for t in sorted(nic))
    if not nic:
        check("NIC2 is not open", "open NIC2, connect the cap and start streaming with its LSL outlet on")
    elif len(nic) > 1:
        check(f"NIC2 is open {len(nic)} times (started {when})",
              "close every NIC2 window, open NIC2 once and connect the cap there, then switch iMotions' LSL EEG "
              "sensor off and on (iMotions reads only one NIC2)")
    else:
        ok(f"NIC2 is open once (started {when})")


# ---------------------------------------------------------------- 2. the decoder
def check_decoder() -> None:
    head("2. The decoder (as live_session.py starts it)")
    notebooks = [ROOT / "preprocessing" / "notebooks" / n for n in
                 ("Phase-1A_Cleaning.ipynb", "Phase-1B_Synchronization.ipynb", "Phase-4_Filtering.ipynb",
                  "Phase-5_Windowing.ipynb")]
    missing = [n.name for n in notebooks if not n.is_file()]
    if missing:
        check(f"preprocessing notebooks missing: {', '.join(missing)}",
              "the decoder runs their code cells; they belong in preprocessing/notebooks")
    t0 = time.time()
    out = io.StringIO()
    try:
        sys.path.insert(0, str(PIPE))
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            import realtime_app as RA
            RA.ValidatedChain()
            system = RA.make_system("v4", [1, 2, 3], [42])
        ok(f"preprocessing chain and {system} loaded in {time.time() - t0:.1f} s")
    except Exception as e:                       # noqa: BLE001
        check(f"the decoder does not load: {type(e).__name__}: {e}",
              "live_session.py would fail the same way; the lines below are its output")
        for line in out.getvalue().strip().splitlines()[-8:]:
            note(line)


# ---------------------------------------------------------------- 3. the arm
def check_arm() -> None:
    import psutil
    head("3. The arm (Kinova Gen3)")
    tasks = PIPE / "robot_tasks"
    gone = [t for t in TASKS if not (tasks / f"{t}.json").is_file()] + \
           (["_home"] if not (tasks / "_home.json").is_file() else [])
    if gone:
        check(f"robot task files missing: {', '.join(gone)}", f"they belong in {tasks}")
    else:
        ok("the five tasks and Home are on disk (" + ", ".join(
            f"{t} {time.strftime('%m-%d', time.localtime((tasks / f'{t}.json').stat().st_mtime))}" for t in TASKS) + ")")
    if not (ROOT / ".venv_robot" / "Scripts" / "python.exe").is_file():
        check(".venv_robot is missing", "robot_server.py runs in it (setup_robot_env.ps1 builds it)")
    iface = next((n for n, addrs in psutil.net_if_addrs().items()
                  if any(a.address == PC_ARM_IP for a in addrs)), None)
    stats = psutil.net_if_stats()
    if iface is None:
        check(f"no network adapter has {PC_ARM_IP}", "Ethernet 2 needs 192.168.1.11 / 255.255.255.0 (set as admin)")
    elif not stats.get(iface) or not stats[iface].isup:
        check(f"{iface} ({PC_ARM_IP}) is not connected",
              "arm cable plugged in and arm switched on? After power-on it takes about a minute to come up")
    else:
        ok(f"{iface} is up with {PC_ARM_IP}")
    try:
        with socket.create_connection((ARM_IP, 10000), timeout=3):
            pass
        ok(f"the arm answers at {ARM_IP}:10000   (full check: robot_server.py --list; then robot_teach.py home)")
    except OSError as e:
        check(f"the arm does not answer at {ARM_IP}:10000 ({e})",
              "switch it on and wait about a minute after power-on, then run this again")


# ---------------------------------------------------------------- 4. the phone
def imotions_phone_ip():
    try:
        text = IMOTIONS_CONFIG.read_text(encoding="utf-8", errors="replace")
        i = text.index('name="EyeTrackingServer"')
        j = text.index('address="', i) + 9
        return text[j:text.index('"', j)]
    except (OSError, ValueError):
        return None


async def _phone_status(ip: str):
    from pupil_labs.realtime_api import Device
    device = Device(ip, 8080)
    try:
        return await asyncio.wait_for(device.get_status(), 8)
    finally:
        with contextlib.suppress(Exception):
            await device.close()


GLASSES_SECONDS = 6.0           # the phone needs ~3 s to start its streams (2026-11-19)


async def _glasses_sample(st, seconds: float = GLASSES_SECONDS) -> dict:
    """Count the gaze and IMU samples of `seconds` (read-only: one more client next to iMotions)."""
    from pupil_labs.realtime_api import receive_gaze_data, receive_imu_data
    from realtime_streams import imu_ok
    s = {"gaze": 0, "imu": 0, "imu_bad": 0, "first": None, "errors": []}
    t0 = time.time()

    async def gaze():
        async for _ in receive_gaze_data(st.direct_gaze_sensor().url, run_loop=False):
            s["gaze"] += 1
            s["first"] = s["first"] or time.time() - t0

    async def imu():
        async for m in receive_imu_data(st.direct_imu_sensor().url, run_loop=False):
            q = m.quaternion
            s["imu" if imu_ok((q.w, q.x, q.y, q.z), m.timestamp_unix_seconds) else "imu_bad"] += 1

    tasks = [asyncio.create_task(gaze()), asyncio.create_task(imu())]
    await asyncio.sleep(seconds)
    for t in tasks:
        t.cancel()
    for r in await asyncio.gather(*tasks, return_exceptions=True):
        if isinstance(r, Exception):
            s["errors"].append(f"{type(r).__name__}: {r}")
    s["span"] = max(0.5, seconds - (s["first"] or seconds))   # seconds after the first gaze sample
    return s


def glasses_verdict(s: dict) -> list:
    """[(good?, text, fix)] for _glasses_sample's counts. Normal (2026-11-19, a fresh client): gaze ~160/s, IMU
    ~100/s once the streams run."""
    replug = "unplug the glasses from the phone for 5 s, plug them back in, and run this again"
    if s["gaze"] == 0:
        return [(False, f"no gaze sample in {GLASSES_SECONDS:.0f} s"
                 + (f" ({'; '.join(s['errors'])})" if s["errors"] else ""),
                 "close and open the Companion app; if that does not help, " + replug)]
    g_rate, i_rate = s["gaze"] / s["span"], s["imu"] / s["span"]
    out = [(g_rate >= 100, f"gaze stream {g_rate:.0f}/s", "close and open the Companion app; " + replug)]
    n_imu = s["imu"] + s["imu_bad"]
    if n_imu and s["imu_bad"] > n_imu / 2:
        out.append((False, f"the glasses' IMU sends zero data ({s['imu_bad']} of {n_imu} samples): the decoder "
                           "would have no head motion", replug))
    else:
        out.append((i_rate >= 50, f"IMU stream {i_rate:.0f}/s", replug))
    return out


def check_phone(ip) -> None:
    head("4. The eye tracker (Neon phone)")
    hint = imotions_phone_ip()
    if not ip:
        check("no --phone given", "read the IP in the Companion app (wifi icon)"
              + (f"; iMotions has {hint} as its eye-tracker address" if hint else ""))
        return
    try:
        st = asyncio.run(_phone_status(ip))
    except Exception as e:                       # noqa: BLE001
        check(f"the phone does not answer at {ip}:8080 ({type(e).__name__}: {e})",
              "Companion app open, phone on the same wifi, IP right? (it changes often)"
              + (f"  iMotions has {hint} as its eye-tracker address" if hint and hint != ip else ""))
        return
    ph = st.phone
    ok(f"{ph.device_name} at {ip} answers")
    try:
        glasses = st.direct_gaze_sensor().connected and st.direct_imu_sensor().connected
    except Exception:                            # noqa: BLE001
        glasses = None
    if glasses is False:
        check("the glasses are not connected to the phone", "plug them into the phone; the Companion app shows them")
    elif glasses:
        ok("glasses connected (gaze and IMU)")
        try:
            sample = asyncio.run(asyncio.wait_for(_glasses_sample(st), GLASSES_SECONDS + 6))
        except Exception as e:                   # noqa: BLE001
            check(f"the glasses' streams could not be read ({type(e).__name__}: {e})",
                  "close and open the Companion app, then run this again")
        else:
            for good, text, fix in glasses_verdict(sample):
                (ok if good else check)(text, *([] if good else [fix]))
    if ph.battery_level < 50:
        check(f"phone battery {ph.battery_level} % ({ph.battery_state})", "charge it: a session takes about 2 hours")
    else:
        ok(f"phone battery {ph.battery_level} % ({ph.battery_state})")
    free_gb = (ph.memory or 0) / 1e9
    if free_gb < 15:
        check(f"phone storage {free_gb:.1f} GB free ({ph.memory_state})",
              "the session video needs several GB per hour: delete or upload old recordings")
    else:
        ok(f"phone storage {free_gb:.1f} GB free")
    rec = st.recording
    if rec is not None and str(getattr(rec, "action", "")).upper() in ("START", "RECORDING"):
        check("the phone is recording already", "stop it in the Companion app; live_session.py starts its own")
    if hint and hint != ip:
        note(f"iMotions has {hint} as its eye-tracker address (only used by iMotions itself; the decoder uses --phone)")


# ---------------------------------------------------------------- 5. iMotions
def capture_imotions(seconds: float):
    sock = socket.create_connection(("127.0.0.1", 8088), timeout=3)
    sock.settimeout(0.5)
    eeg, emg, counts, buf = [], [], {}, b""
    t0 = time.time()
    try:
        while time.time() - t0 < seconds:
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                break
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for raw in lines:
                f = raw.decode("utf-8", "replace").rstrip("\r").split(";")
                if len(f) < 3:
                    continue
                counts[f[1]] = counts.get(f[1], 0) + 1
                try:
                    if f[1] == "Lab Streaming Layer/EEG" and len(f) >= 14:
                        eeg.append([float(x) for x in f[6:14]])
                    elif f[1] == "Biosignalsplux" and len(f) >= 14:
                        emg.append([float(f[7 + 2 * i]) for i in range(4)])
                except ValueError:
                    pass
    finally:
        sock.close()
    return time.time() - t0, counts, eeg, emg


def eeg_contact(eeg: list) -> tuple:
    """(verdict, text). No contact (10-28; Sub-43 from trial 16): 1-40 Hz inter-channel correlation 0.97-1.00 and
    the same spread on all channels; good contact (Sub-43 trials 10-15): 0.71-0.84, 8-35 uV, different per channel."""
    import numpy as np
    from scipy.signal import butter, sosfiltfilt
    x = np.asarray(eeg, float)
    if len(x) < 1000:
        return "short", f"only {len(x)} EEG samples: too few to judge contact"
    y = sosfiltfilt(butter(4, [1, 40], btype="band", fs=500.0, output="sos"), x - x.mean(0), axis=0)
    sd = y.std(0)
    flat = [i + 1 for i, s in enumerate(sd) if s < 0.5]
    c = np.corrcoef(y.T)
    r = float(np.nanmean(c[np.triu_indices(8, 1)]))
    txt = (f"1-40 Hz channel correlation {r:.2f} (contact ~0.7-0.85, none ~1.00); spread "
           + " ".join(f"{s:.0f}" for s in sd) + " uV")
    if flat:
        return "flat", txt + f"; flat channels {flat}"
    if r >= 0.95:
        return "none", txt
    if r >= 0.90:
        return "doubtful", txt
    return "contact", txt


def check_imotions(seconds: float, need_eeg: bool, safe: bool) -> None:
    head(f"5. iMotions Event Forwarding (127.0.0.1:8088, {seconds:.0f} s)")
    if not safe:
        check("skipped: a session or decoder is running (it holds the iMotions stream)", "end it first (check 1)")
        return
    try:
        dur, counts, eeg, emg = capture_imotions(seconds)
    except OSError as e:
        check(f"iMotions does not answer on 8088 ({e})",
              "start iMotions; Global Settings > API > Event Forwarding: on, TCP, port 8088, 'Outside slideshow'")
        return
    if not counts:
        check("iMotions answers but sends nothing", "sensors Collecting in iMotions? 'Outside slideshow' ticked?")
        return
    others = ", ".join(f"{k} {v / dur:.0f}/s" for k, v in sorted(counts.items())
                       if k not in ("Lab Streaming Layer/EEG", "Biosignalsplux"))
    rate_eeg, rate_emg = len(eeg) / dur, len(emg) / dur
    if rate_eeg < 400:
        (check if need_eeg else note)(
            f"EEG {rate_eeg:.0f} samples/s (500 expected)" + ("" if need_eeg else "  (not needed for the no-EEG part)"),
            *(["NIC2: Enobio connected and streaming with the LSL outlet on; iMotions: the LSL EEG sensor "
               "Collecting (switch it off and on if NIC2 was restarted after iMotions)"] if need_eeg else []))
    else:
        ok(f"EEG {rate_eeg:.0f} samples/s")
        verdict, txt = eeg_contact(eeg)
        if verdict == "contact":
            ok(f"EEG looks like scalp contact: {txt}")
        elif verdict in ("none", "flat", "doubtful"):
            msg = {"none": "EEG has NO scalp contact (all channels the same)",
                   "flat": "EEG has flat channels",
                   "doubtful": "EEG contact doubtful"}[verdict]
            fix = ("expected while the cap is not on the participant; once it is on with gel, run this again. "
                   "If it stays: NIC2 contact view, press the electrodes on, add gel")
            (check if need_eeg else note)(f"{msg}: {txt}", *([fix] if need_eeg else []))
        else:
            note(txt)
    if rate_emg < 400:
        check(f"EMG {rate_emg:.0f} samples/s (500 expected)", "Biosignalsplux switched on and Collecting in iMotions")
    else:
        ok(f"EMG {rate_emg:.0f} samples/s")
        import numpy as np
        sat = np.mean(np.abs(np.asarray(emg)) >= 1.49, axis=0)
        bad = [f"ch{i + 1} {s:.0%}" for i, s in enumerate(sat) if s > 0.05]
        if bad:
            check(f"EMG saturated ({', '.join(bad)} of samples at +-1.5 mV)",
                  "electrodes or ground off the skin (expected before the participant is wired)")
        else:
            ok("EMG not saturated")
    if others:
        note(f"also forwarded: {others}")


# ---------------------------------------------------------------- 6. plan and disk
def check_plan(name) -> None:
    head("6. The plan and the disk")
    if name:
        sys.path.insert(0, str(PIPE))
        import live_session as LS
        for plan_name in (name, name + LS.NOEEG_SUFFIX):
            sdir = LIVE / "subjects" / plan_name
            if not (sdir / "plan.csv").is_file():
                sheet = LIVE / "run_sheets" / f"Run_sheet_{name}.xlsx"
                ok(f"{plan_name}: new; the session draws its plan at the first start"
                   + (f" (the order in {sheet.name})" if sheet.is_file() else ""))
                continue
            plan, prog = LS.read_plan(sdir / "plan.csv"), LS.read_progress(sdir / "progress.csv")
            done = sum(1 for s in LS.status_of(prog).values() if s == "done")
            ok(f"{plan_name}: {done} of {len(plan)} plan trials done ({len(prog)} attempts so far); the same "
               "command continues it")
    free = shutil.disk_usage(LIVE).free / 1e9
    (ok if free >= 20 else check)(f"disk: {free:.0f} GB free", *([] if free >= 20 else
                                                                   ["a session needs about 3 GB (raw streams)"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phone", default=None, help="the Neon phone's IP (Companion app)")
    ap.add_argument("--name", default=None, help="the participant, e.g. P01")
    ap.add_argument("--part", choices=("all", "noEEG"), default="all", help="noEEG: the EEG is not needed")
    ap.add_argument("--seconds", type=float, default=6.0, help="how long to listen to iMotions")
    ap.add_argument("--no-decoder", action="store_true", help="skip loading the decoder (check 2)")
    a = ap.parse_args()
    print(f"{BOLD}preflight {time.strftime('%Y-%m-%d %H:%M')}: read-only, starts nothing{RESET}")
    safe = check_processes()
    check_nic2(a.part == "all")
    if not a.no_decoder:
        check_decoder()
    check_arm()
    check_phone(a.phone)
    check_imotions(a.seconds, a.part == "all", safe)
    check_plan(a.name)
    print()
    if problems:
        print(f"{RED}{BOLD}{len(problems)} thing(s) to CHECK{RESET} (above, with what to do). Run this again after "
              "fixing them.", flush=True)
        return 1
    print(f"{GREEN}{BOLD}All checks OK.{RESET} Start window 1 (robot_server.py).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
