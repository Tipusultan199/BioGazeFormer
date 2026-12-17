"""realtime_streams.py -- the live data sources, kept free of pandas/torch.

Runs in its own process under realtime_intent.py. Decoding is CPU-bound Python
(pandas), and in one process it held the GIL long enough to stall the stream
readers' event loop for seconds at a time (asyncio debug: 0.1 s callbacks,
health task woke 6 s late). Here the readers only parse, convert and forward
samples in small batches over a multiprocessing queue.

Both processes use time.perf_counter(), which on Windows is the system-wide
QueryPerformanceCounter, so sample times agree across the process boundary.
"""
from __future__ import annotations

import asyncio
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

G = 9.80665
PITCH_OFFSET, ROLL_OFFSET, YAW_OFFSET = 90.0, 7.0, 0.0
TICK_TO_ARRIVAL_S = 0.020           # forwarding line arrives ~20 ms after the receipt tick

GAZE_COLS = ["ET_TimeSignal", "ET_PupilLeft", "ET_PupilRight", "ET_DistanceLeft", "ET_DistanceRight",
             "ET_GazeLeftx", "ET_GazeLefty", "ET_GazeRightx", "ET_GazeRighty",
             "ET_ValidityLeftEye", "ET_ValidityRightEye", "ET_CameraLeftX", "ET_CameraLeftY",
             "ET_CameraRightX", "ET_CameraRightY", "ET_Blink",
             "ET_Gaze3dEyeballXLeft", "ET_Gaze3dEyeballYLeft", "ET_Gaze3dEyeballZLeft",
             "ET_Gaze3dEyeballXRight", "ET_Gaze3dEyeballYRight", "ET_Gaze3dEyeballZRight",
             "ET_Gaze3dOpticalAxisXLeft", "ET_Gaze3dOpticalAxisYLeft", "ET_Gaze3dOpticalAxisZLeft",
             "ET_Gaze3dOpticalAxisXRight", "ET_Gaze3dOpticalAxisYRight", "ET_Gaze3dOpticalAxisZRight",
             "ET_Fixation", "ET_Worn"]
IMU_COLS = ["ET_GyroX", "ET_GyroY", "ET_GyroZ", "ET_AccX", "ET_AccY", "ET_AccZ",
            "ET_HeadRotationPitch", "ET_HeadRotationYaw", "ET_HeadRotationRoll"]


def no_power_throttling() -> bool:
    """Opt this process out of Windows power throttling ("EcoQoS").

    Windows parks a background console process on efficiency cores: measured on
    this PC (i7-12700), one decode cycle took ~1250 ms throttled and ~355 ms not.
    """
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class _State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    h = k32.GetCurrentProcess()
    k32.SetPriorityClass(h, 0x00008000)                 # ABOVE_NORMAL_PRIORITY_CLASS
    # ProcessPowerThrottling (4): control EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION, state 0 = off
    st = _State(1, 0x1 | 0x4, 0)
    return bool(k32.SetProcessInformation(h, 4, ctypes.byref(st), ctypes.sizeof(st)))


def neon_gaze_row(g) -> list:
    """One Neon real-time gaze + eye-state sample as iMotions' export columns (GAZE_COLS order)."""
    x, y = float(g.x), float(g.y)
    return [float(g.timestamp_unix_seconds) * 1000.0,
            float(g.pupil_diameter_left), float(g.pupil_diameter_right), -1.0, -1.0,
            x, y, x, y, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 0.0,
            float(g.eyeball_center_left_x), float(g.eyeball_center_left_y), float(g.eyeball_center_left_z),
            float(g.eyeball_center_right_x), float(g.eyeball_center_right_y), float(g.eyeball_center_right_z),
            float(g.optical_axis_left_x), float(g.optical_axis_left_y), float(g.optical_axis_left_z),
            float(g.optical_axis_right_x), float(g.optical_axis_right_y), float(g.optical_axis_right_z),
            0.0, 255.0 if g.worn else 0.0]


def neon_imu_row(gyro, accel, quat_xyzw) -> list:
    """Gyro (deg/s), accel (g) and quaternion as iMotions' IMU_COLS, before interpolation."""
    e0, e1, e2 = Rotation.from_quat(quat_xyzw).as_euler("xyz", degrees=True)
    return [gyro[0], gyro[1], gyro[2], accel[0] * G, accel[1] * G, accel[2] * G,
            e0 + PITCH_OFFSET, e2 + YAW_OFFSET, e1 + ROLL_OFFSET]


def imu_ok(quat_wxyz, ts) -> bool:
    """False for an IMU sample sent while the glasses' IMU has stalled: a zero quaternion (scipy refuses it) or a
    timestamp before 2001. On 2026-11-19 (Sub-44, part 2) every IMU sample was such a sample. Each one stopped the IMU
    task with ValueError('Found zero norm quaternions'), the whole phone link restarted every ~4 s, and gaze came at
    ~20/s instead of ~200/s (ET missing in most windows). Unplugging the glasses from the phone resets the IMU."""
    return any(float(v) != 0.0 for v in quat_wxyz) and float(ts) > 1e9


class SkippedImu:
    """Counts the IMU samples imu_ok leaves out; says so at once, then at most every 30 s while it lasts."""

    def __init__(self):
        self.n, self.t_said = 0, None

    def add(self):
        self.n += 1
        now = time.time()
        if self.t_said is None or now - self.t_said > 30.0:
            print(f"[neon] the glasses' IMU sends zero data ({self.n} samples left out so far): head motion is "
                  "missing. Unplug the glasses from the phone for 5 s and plug them back in", flush=True)
            self.t_said = now


def parse_imotions_line(line: str, arrival_perf: float, bufs):
    f = line.rstrip("\r\n").split(";")
    if len(f) < 6:
        return
    try:
        if f[1] == "Lab Streaming Layer/EEG" and len(f) >= 14:
            f3 = float(f[3])
            receipt = f3 / 1e7 if f3 > 1e9 else arrival_perf - TICK_TO_ARRIVAL_S
            bufs.add_eeg(receipt, float(f[5]), [float(x) for x in f[6:14]])
        elif f[1] == "Biosignalsplux" and len(f) >= 14:
            f3 = float(f[3])
            receipt = f3 / 1e7 if f3 > 1e9 else arrival_perf - TICK_TO_ARRIVAL_S
            bufs.add_emg(receipt, float(f[5]), [float(x) for x in f[6:14]])
    except ValueError:
        pass


async def imotions_source(bufs, host, port, stop):
    while not stop.is_set():
        try:
            reader, writer = await asyncio.open_connection(host, port)
        except OSError as e:
            print(f"[imotions] cannot connect to {host}:{port} ({e}); retrying in 3 s", flush=True)
            await asyncio.sleep(3)
            continue
        print(f"[imotions] connected to {host}:{port}", flush=True)
        n = 0
        try:
            while not stop.is_set():
                line = await reader.readline()
                if not line:
                    print("[imotions] connection closed; reconnecting", flush=True)
                    break
                text = line.decode("utf-8", "replace")
                perf = time.perf_counter()
                parse_imotions_line(text, perf, bufs)
                rec = getattr(bufs, "recorder", None)
                if rec is not None:
                    rec.line(time.time(), perf, text)
                n += 1
                # readline() returns without yielding while lines are already buffered,
                # and at ~1200 lines/s they always are: yield so the glasses stream and
                # the stop timer get to run.
                if n % 200 == 0:
                    await asyncio.sleep(0)
        except (OSError, ValueError, asyncio.IncompleteReadError) as e:
            # 2026-11-19 (Sub-44): Biosignalsplux crashed, iMotions restarted, and the reset connection
            # (ConnectionResetError) ended this reader for good: no EMG for the rest of the session. Reconnect.
            print(f"[imotions] connection lost ({type(e).__name__}: {e}); reconnecting", flush=True)
            await asyncio.sleep(1)
        finally:
            writer.close()


class Clock:
    """phone unix time -> PC performance-counter time."""

    def __init__(self):
        self.offset_s = None                       # PC unix - phone unix
        self.unix_minus_perf = self._measure()

    @staticmethod
    def _measure():
        return float(np.median([time.time() - time.perf_counter() for _ in range(7)]))

    def to_perf(self, phone_unix):
        return phone_unix + (self.offset_s or 0.0) - self.unix_minus_perf


IMU_GAP_TOLERANCE_S = 1.0


def imu_clock_gap(gaze_arrival_minus_ts, imu_arrival_minus_ts) -> float:
    """Seconds to ADD to IMU timestamps to put them on the gaze clock.

    The phone can stamp IMU and gaze on clocks that disagree by hours: on 2026-09-18 every IMU
    sample was 104,543 s (29 h) behind gaze, so it fell outside every decoding window and the 9
    head-motion ET channels (gyro, accel, head rotation) were silently missing from all live
    windows. Both streams arrive over the same link, so the difference of their median
    (arrival - timestamp) is the gap between the two phone clocks (network jitter ~+-25 ms).
    Gaps below IMU_GAP_TOLERANCE_S are left alone (2026-10-07: -0.06 s, i.e. clocks agree).
    """
    gap = float(np.median(imu_arrival_minus_ts) - np.median(gaze_arrival_minus_ts))
    return gap if abs(gap) > IMU_GAP_TOLERANCE_S else 0.0


class ImuClockAligner:
    """Live version of imu_clock_gap: running medians of arrival - timestamp per stream."""

    def __init__(self, n=400, min_samples=50):
        import collections
        self.gaze = collections.deque(maxlen=n)
        self.imu = collections.deque(maxlen=n)
        self.min_samples = min_samples
        self.reported = None

    def add_gaze(self, ts):
        self.gaze.append(time.time() - ts)

    def correction(self, ts):
        """Record one IMU sample; return the shift to add, or None while still unknown."""
        self.imu.append(time.time() - ts)
        if len(self.gaze) < self.min_samples or len(self.imu) < self.min_samples:
            return None
        gap = imu_clock_gap(self.gaze, self.imu)
        if gap and (self.reported is None or abs(gap - self.reported) > 1.0):
            print(f"[neon] IMU clock is {gap:+.1f} s off the gaze clock; IMU timestamps re-aligned", flush=True)
            self.reported = gap
        return gap


async def neon_source(bufs, clock: Clock, phone, port, stop):
    from pupil_labs.realtime_api import Device, receive_gaze_data, receive_imu_data
    from pupil_labs.realtime_api.time_echo import TimeOffsetEstimator
    warned_unplugged = False
    skipped = SkippedImu()
    while not stop.is_set():
        device = Device(phone, port)
        try:
            status = await device.get_status()
        except asyncio.CancelledError:
            await device.close()
            raise
        except Exception as e:
            await device.close()
            print(f"[neon] cannot reach the phone at {phone}:{port} ({e}); retrying in 3 s", flush=True)
            await asyncio.sleep(3)
            continue
        try:
            glasses_on = status.direct_gaze_sensor().connected and status.direct_imu_sensor().connected
        except Exception:
            glasses_on = True                       # unknown status format: just try to stream
        if not glasses_on:
            if not warned_unplugged:
                print(f"[neon] the phone at {phone} answers, but the glasses are not connected to it "
                      f"(plug them into the phone and open the Neon Companion app); waiting", flush=True)
                warned_unplugged = True
            await device.close()
            await asyncio.sleep(3)
            continue
        warned_unplugged = False
        est = TimeOffsetEstimator(status.phone.ip, status.phone.time_echo_port)
        rec = getattr(bufs, "recorder", None)
        e = await est.estimate(number_of_measurements=20)
        if e is not None:
            clock.offset_s = e.time_offset_ms.mean / 1000.0
            if rec is not None:
                rec.clock(e)
        print(f"[neon] connected to {status.phone.device_name} at {phone}, battery "
              f"{status.phone.battery_level}%, clock offset {clock.offset_s * 1000 if clock.offset_s is not None else float('nan'):.1f} ms", flush=True)

        aligner = ImuClockAligner()

        async def gaze():
            async for g in receive_gaze_data(status.direct_gaze_sensor().url, run_loop=True):
                if rec is not None:
                    rec.gaze(g)
                aligner.add_gaze(g.timestamp_unix_seconds)
                if not hasattr(g, "pupil_diameter_left"):
                    continue                          # eye-state stream not enabled on the phone
                bufs.add_gaze(clock.to_perf(g.timestamp_unix_seconds), neon_gaze_row(g))

        async def imu():
            async for m in receive_imu_data(status.direct_imu_sensor().url, run_loop=True):
                if rec is not None:
                    rec.imu(m)                        # raw timestamps kept; replay re-aligns the same way
                q = m.quaternion
                if not imu_ok((q.w, q.x, q.y, q.z), m.timestamp_unix_seconds):
                    skipped.add()                     # 2026-11-19: a bad IMU sample must not stop the gaze stream
                    continue
                shift = aligner.correction(m.timestamp_unix_seconds)
                if shift is None:
                    continue                          # first ~0.5 s: clock gap not yet measured
                try:
                    row = neon_imu_row((m.gyro_data.x, m.gyro_data.y, m.gyro_data.z),
                                       (m.accel_data.x, m.accel_data.y, m.accel_data.z), (q.x, q.y, q.z, q.w))
                except ValueError:
                    skipped.add()
                    continue
                bufs.add_imu(clock.to_perf(m.timestamp_unix_seconds + shift), row)

        async def resync():
            while True:
                await asyncio.sleep(10)
                r = await est.estimate(number_of_measurements=10)
                if r is not None:
                    clock.offset_s = r.time_offset_ms.mean / 1000.0
                    if rec is not None:
                        rec.clock(r)
                clock.unix_minus_perf = Clock._measure()

        tasks = [asyncio.create_task(x()) for x in (gaze, imu, resync)]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for t in done:
                if t.exception():
                    print(f"[neon] stream stopped: {t.exception()!r}; reconnecting", flush=True)
        finally:
            for t in tasks:
                t.cancel()
            await device.close()


class Recorder:
    """Raw copy of everything the live decoder receives, in live_capture.py's layout.

    Every row keeps both PC clocks at arrival (pc_unix, pc_perf), so a session can be
    replayed exactly with realtime_intent.py --replay-capture and re-analysed later.
    """

    def __init__(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.files = []
        self.imo = self._open(folder / "imotions.txt")
        self.gaze_w = None
        self.gaze_f = self._open(folder / "neon_gaze.csv")
        self.imu_w = csv.writer(self._open(folder / "neon_imu.csv"))
        self.imu_w.writerow(["pc_unix", "pc_perf", "gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y",
                             "accel_z", "quat_w", "quat_x", "quat_y", "quat_z", "timestamp_unix_seconds"])
        self.clock_w = csv.writer(self._open(folder / "clock.csv"))
        self.clock_w.writerow(["pc_unix", "pc_perf", "offset_ms_mean", "offset_ms_std", "roundtrip_ms_mean"])

    def _open(self, path):
        f = open(path, "w", newline="", encoding="utf-8", buffering=1 << 16)
        self.files.append(f)
        return f

    @staticmethod
    def _stamp():
        return f"{time.time():.6f}", f"{time.perf_counter():.6f}"

    def line(self, unix, perf, text):
        self.imo.write(f"{unix:.6f}\t{perf:.6f}\t{text.rstrip()}\n")

    def gaze(self, g):
        if self.gaze_w is None:
            self.gaze_w = csv.writer(self.gaze_f)
            self.gaze_w.writerow(["pc_unix", "pc_perf", *g._fields])
        self.gaze_w.writerow([*self._stamp(), *(int(v) if isinstance(v, bool) else v for v in g)])

    def imu(self, m):
        g, a, q = m.gyro_data, m.accel_data, m.quaternion
        self.imu_w.writerow([*self._stamp(), g.x, g.y, g.z, a.x, a.y, a.z, q.w, q.x, q.y, q.z,
                             m.timestamp_unix_seconds])

    def clock(self, e):
        self.clock_w.writerow([*self._stamp(), f"{e.time_offset_ms.mean:.3f}", f"{e.time_offset_ms.std:.3f}",
                               f"{e.roundtrip_duration_ms.mean:.3f}"])

    def flush(self):
        for f in self.files:
            f.flush()

    def close(self):
        for f in self.files:
            f.close()


class BatchSink:
    """Collects samples like Buffers' ingest methods and ships them in batches."""

    def __init__(self, queue, max_items=300, max_age_s=0.02, recorder=None):
        self.q, self.max_items, self.max_age = queue, max_items, max_age_s
        self.recorder = recorder
        self.batch, self.t = [], time.perf_counter()

    def _add(self, item):
        self.batch.append(item)
        if len(self.batch) >= self.max_items or time.perf_counter() - self.t >= self.max_age:
            self.flush()

    def flush(self):
        if self.batch:
            self.q.put(self.batch)
            self.batch = []
        self.t = time.perf_counter()

    def add_eeg(self, receipt, lsl, chans):
        self._add(("EEG", receipt, lsl, chans))

    def add_emg(self, receipt, sn, raw_mv):
        self._add(("EMG", receipt, sn, raw_mv))

    def add_gaze(self, t, row):
        self._add(("GAZE", t, row))

    def add_imu(self, t, row):
        self._add(("IMU", t, row))


def stream_worker(queue, stop, phone, phone_port, imotions_port, record_dir=None):
    """Process entry point: read iMotions and the Neon phone until `stop` is set.

    With record_dir, every raw sample is also written there (see Recorder).
    """
    # Tell the parent the process is up. multiprocessing closes this child's inherited
    # stdin during start-up, and on Windows that close waits for any read the parent is
    # blocked in -- so the parent must not start reading console commands before this.
    queue.put([("READY", time.perf_counter())])
    no_power_throttling()
    import logging
    # aiortsp logs "unable to create requested socket pair" for each UDP port pair it
    # tries before falling back; the streams work, the lines only bury real messages.
    # When the glasses are unplugged it also logs "Error on stream ... Reconnecting" every
    # second. Its readers call setLevel() on every reconnect, so disable the loggers
    # instead; neon_source and the health report say what is wrong in plain words.
    for name in ("rtp", "rtp.session", "rtsp_client", "aiortsp", "aiortsp.rtsp.reader",
                 "aiortsp.rtsp.session", "aiortsp.rtsp.connection"):
        logging.getLogger(name).disabled = True
    sink = BatchSink(queue, recorder=Recorder(record_dir) if record_dir else None)
    clock = Clock()

    async def run():
        async def flusher():
            k = 0
            while not stop.is_set():
                await asyncio.sleep(0.02)
                sink.flush()
                k += 1
                if sink.recorder is not None and k % 50 == 0:     # raw files every ~1 s
                    sink.recorder.flush()
        tasks = [asyncio.create_task(imotions_source(sink, "127.0.0.1", imotions_port, stop)),
                 asyncio.create_task(flusher())]
        if phone:
            tasks.append(asyncio.create_task(neon_source(sink, clock, phone, phone_port, stop)))
        else:
            print("[neon] no phone IP given (--phone): the eye tracker is not read", flush=True)
        while not stop.is_set():
            await asyncio.sleep(0.1)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    finally:
        if sink.recorder is not None:
            sink.recorder.close()
