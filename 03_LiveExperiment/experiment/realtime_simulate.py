"""realtime_simulate.py -- rehearse a live session at the desk, without sensors.

    python realtime_intent.py --simulate ../Live/sessions/<session> --drop EEG
    python run_experiment.py --name Rehearsal --simulate ../Live/sessions/<session> --drop EEG

Streams a recorded session's raw/ folder (imotions.txt, neon_gaze.csv, neon_imu.csv, clock.csv) into the live
decoder in real time, the way stream_worker delivers the live sensors: the same message batches over the same
queue, at the pace the samples originally arrived, every sample moved onto the current clock. The decoder, the
dashboard, the protocol runner and the analysis cannot tell the difference, so the whole chain can be tested
before a participant arrives. The decoded tasks follow the recording, not the cues of the rehearsal. The
recording is looped, with 2 s of silence between passes.

With record_dir, the moved streams are saved like a live session's raw/ folder, so a rehearsal can be replayed
and analysed (live_analysis.py) like a real session.
"""
from __future__ import annotations

import csv
import heapq
import statistics
import time
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

from realtime_streams import (BatchSink, Clock, Recorder, imu_clock_gap, imu_ok, neon_gaze_row, neon_imu_row,
                              no_power_throttling, parse_imotions_line)

EMG_FS = 500.0
SOURCES = ("Lab Streaming Layer/EEG", "Biosignalsplux")


def source_folder(path) -> Path:
    """A session folder or its raw/ folder -> the folder holding imotions.txt."""
    p = Path(path)
    for cand in (p / "raw", p):
        if (cand / "imotions.txt").is_file():
            return cand.resolve()
    raise FileNotFoundError(f"no imotions.txt in {p} or {p / 'raw'}")


def _median(xs, default=0.0):
    return statistics.median(xs) if xs else default


def load(folder):
    """All samples of a capture, each list sorted by its arrival time on the recording PC."""
    folder = Path(folder)
    clock = {"offset_ms": 0.0, "std_ms": 0.0, "rtt_ms": 0.0}
    if (folder / "clock.csv").is_file():
        with (folder / "clock.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        clock = {"offset_ms": _median([float(r["offset_ms_mean"]) for r in rows]),
                 "std_ms": _median([float(r["offset_ms_std"]) for r in rows]),
                 "rtt_ms": _median([float(r["roundtrip_ms_mean"]) for r in rows])}

    gaze, Gaze = [], None
    if (folder / "neon_gaze.csv").is_file():
        with (folder / "neon_gaze.csv").open(encoding="utf-8", errors="replace") as f:
            rd = csv.reader(f)
            head = next(rd, None)
            if head and head[:2] == ["pc_unix", "pc_perf"]:
                Gaze = namedtuple("Gaze", head[2:])
                i_worn = head[2:].index("worn") if "worn" in head else None
                for r in rd:
                    if len(r) != len(head):
                        continue
                    try:
                        vals = [float(v) for v in r[2:]]
                    except ValueError:
                        continue
                    if i_worn is not None:
                        vals[i_worn] = bool(vals[i_worn])
                    gaze.append((float(r[1]), float(r[0]), Gaze(*vals)))

    imu = []
    if (folder / "neon_imu.csv").is_file():
        with (folder / "neon_imu.csv").open(encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                try:
                    row = (float(r["pc_perf"]), float(r["pc_unix"]),
                           tuple(float(r[k]) for k in ("gyro_x", "gyro_y", "gyro_z")),
                           tuple(float(r[k]) for k in ("accel_x", "accel_y", "accel_z")),
                           tuple(float(r[k]) for k in ("quat_w", "quat_x", "quat_y", "quat_z")),
                           float(r["timestamp_unix_seconds"]))
                except (KeyError, TypeError, ValueError):
                    continue
                if imu_ok(row[4], row[5]):           # zero data from a stalled IMU is left out, as live
                    imu.append(row)

    lines = []
    with (folder / "imotions.txt").open(encoding="utf-8", errors="replace") as f:
        for ln in f:
            p = ln.rstrip("\r\n").split("\t", 2)
            if len(p) != 3:
                continue
            try:
                lines.append((float(p[1]), float(p[0]), p[2]))
            except ValueError:
                continue

    # phone-clock relation of the recording PC (replay_capture does the same)
    ump = _median([u - pf for pf, u, _ in gaze]) if gaze else _median([u - pf for pf, u, _ in lines])
    imu_shift = 0.0
    if gaze and imu:
        imu_shift = imu_clock_gap([u - g.timestamp_unix_seconds for _, u, g in gaze],
                                  [u - ts for _, u, *_, ts in imu])
    firsts = [x[0][0] for x in (gaze, imu, lines) if x]
    lasts = [x[-1][0] for x in (gaze, imu, lines) if x]
    if not firsts:
        raise ValueError(f"{folder}: no samples")
    return SimpleNamespace(clock=clock, gaze=gaze, imu=imu, lines=lines, ump=ump, imu_shift=imu_shift,
                           first=min(firsts), last=max(lasts))


def _shift_line(text: str, dt: float, sn_shift: int) -> str:
    """Move one iMotions forwarding line by dt seconds: receipt tick, LSL time (EEG) or sample number (EMG)."""
    f = text.split(";")
    if len(f) < 14 or f[1] not in SOURCES:
        return text
    try:
        tick = float(f[3])
        if tick > 1e9:
            f[3] = str(int(round(tick + dt * 1e7)))
        if f[1] == SOURCES[0]:
            f[5] = repr(float(f[5]) + dt)
        else:
            f[5] = str(int(round(float(f[5]))) + sn_shift)
    except ValueError:
        return text
    return ";".join(f)


def simulate_worker(queue, stop, folder, record_dir=None, loop=True):
    """Process entry point, a drop-in for realtime_streams.stream_worker."""
    queue.put([("READY", time.perf_counter())])
    no_power_throttling()
    folder = Path(folder)
    t_load = time.perf_counter()
    d = load(folder)
    sink = BatchSink(queue, recorder=Recorder(record_dir) if record_dir else None)
    rec = sink.recorder
    span = d.last - d.first
    print(f"[simulate] {folder.parent.name if folder.name == 'raw' else folder.name}: {span / 60:.1f} min, "
          f"{len(d.lines)} iMotions lines, {len(d.gaze)} gaze, {len(d.imu)} IMU samples "
          f"(loaded in {time.perf_counter() - t_load:.1f} s)", flush=True)
    print("[imotions] connected (simulated)", flush=True)
    print(f"[neon] connected (simulated), clock offset {d.clock['offset_ms']:.1f} ms", flush=True)

    offset_s = d.clock["offset_ms"] / 1000.0
    n_pass = 0
    try:
        while not stop.is_set():
            ump_now = Clock._measure()
            dt = time.perf_counter() + 0.2 - d.first          # recorded arrival + dt = now
            sn_shift = int(round(dt * EMG_FS))
            ts_shift = dt + (ump_now - d.ump)                 # phone timestamps, so to_perf() lands on +dt
            if rec is not None:
                rec.clock(SimpleNamespace(time_offset_ms=SimpleNamespace(mean=d.clock["offset_ms"],
                                                                         std=d.clock["std_ms"]),
                                          roundtrip_duration_ms=SimpleNamespace(mean=d.clock["rtt_ms"])))
            items = heapq.merge(((pf, 0, x) for pf, _, x in d.lines),
                                ((pf, 1, g) for pf, _, g in d.gaze),
                                ((x[0], 2, x) for x in d.imu), key=lambda t: (t[0], t[1]))
            t_flush = t_rec = time.perf_counter()
            for pf, kind, x in items:
                due = pf + dt
                while True:
                    now = time.perf_counter()
                    if now - t_flush >= 0.02:
                        sink.flush()
                        t_flush = now
                    if now >= due or stop.is_set():
                        break
                    time.sleep(min(0.01, due - now))
                if stop.is_set():
                    break
                if kind == 0:
                    text = _shift_line(x, dt, sn_shift)
                    parse_imotions_line(text, now, sink)
                    if rec is not None:
                        rec.line(time.time(), now, text)
                elif kind == 1:
                    g = x._replace(timestamp_unix_seconds=x.timestamp_unix_seconds + ts_shift)
                    if rec is not None:
                        rec.gaze(g)
                    sink.add_gaze(g.timestamp_unix_seconds + offset_s - ump_now, neon_gaze_row(g))
                else:
                    _, _, gyro, acc, (qw, qx, qy, qz), ts = x
                    ts2 = ts + ts_shift
                    if rec is not None:
                        rec.imu(SimpleNamespace(gyro_data=SimpleNamespace(x=gyro[0], y=gyro[1], z=gyro[2]),
                                                accel_data=SimpleNamespace(x=acc[0], y=acc[1], z=acc[2]),
                                                quaternion=SimpleNamespace(w=qw, x=qx, y=qy, z=qz),
                                                timestamp_unix_seconds=ts2))
                    sink.add_imu(ts2 + d.imu_shift + offset_s - ump_now,
                                 neon_imu_row(gyro, acc, (qx, qy, qz, qw)))
                if rec is not None and now - t_rec >= 1.0:
                    rec.flush()
                    t_rec = now
            sink.flush()
            n_pass += 1
            if not loop or stop.is_set():
                break
            print(f"[simulate] end of the recording (pass {n_pass}); starting again in 2 s", flush=True)
            t_end = time.perf_counter() + 2.0
            while not stop.is_set() and time.perf_counter() < t_end:
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        sink.flush()
        if rec is not None:
            rec.close()
