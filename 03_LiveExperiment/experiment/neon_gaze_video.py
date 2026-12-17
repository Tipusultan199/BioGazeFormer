"""neon_gaze_video.py -- the Neon scene video WITH the red gaze circle, from a recording folder copied from the phone
(2026-11-11).

The Companion app draws the gaze circle while it plays a recording; the video file itself has none. This script
draws it from the recording's own gaze data (gaze ps1.raw/.time, 200 Hz; no circle while the glasses are not worn)
on every frame, and writes MP4 files (H.264, with the phone's sound, so the spoken cues are heard).

    ..\\.venv\\Scripts\\python.exe neon_gaze_video.py "<recording folder>" --list              the trials in it
    ..\\.venv\\Scripts\\python.exe neon_gaze_video.py "<recording folder>" --trials 23 38      one clip per trial
    ..\\.venv\\Scripts\\python.exe neon_gaze_video.py "<recording folder>" --all-trials        every trial
    ..\\.venv\\Scripts\\python.exe neon_gaze_video.py "<recording folder>" --from 12:30 --to 13:10
    ..\\.venv\\Scripts\\python.exe neon_gaze_video.py "<recording folder>" --full               the whole video

<recording folder> is the folder copied from the phone (it holds "Neon Scene Camera v1 ps1.mp4", "gaze ps1.raw",
event.txt ...). The files go to "<recording folder>_gaze_clips", named like T38_B_delib_Wave.mp4: from 1 s before
the trial's start to 1 s after its end. The T numbers are the session's trial numbers (the markers live_session.py
sent: "T38 trial_start B delib Wave"; the same numbers as the Excel file's Trial column). A trial marked bad
(redone) gets "_redone" in its name; --skip-redone leaves those out.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np

RADIUS, THICK = 38, 7          # the circle on the 1600 x 1200 scene video (px), about the Companion app's size
COLOR = (255, 0, 0)            # red
PRE, POST = 1.0, 1.0           # s before the trial start / after the trial end
MAX_GAP_NS = 50_000_000        # no circle when the nearest gaze sample is more than 50 ms away


class Recording:
    def __init__(self, folder: Path):
        self.folder = folder
        self.video = folder / "Neon Scene Camera v1 ps1.mp4"
        for p in (self.video, folder / "Neon Scene Camera v1 ps1.time", folder / "gaze ps1.raw", folder / "gaze ps1.time"):
            if not p.is_file():
                raise SystemExit(f"{p.name} is missing in {folder}: copy the whole recording folder from the phone")
        self.ft = np.fromfile(folder / "Neon Scene Camera v1 ps1.time", dtype="<u8").astype(np.int64)
        gt = np.fromfile(folder / "gaze ps1.time", dtype="<u8").astype(np.int64)
        g = np.fromfile(folder / "gaze ps1.raw", dtype="<f4").reshape(-1, 2)
        w = folder / "worn ps1.raw"
        worn = np.fromfile(w, dtype="u1") if w.is_file() else np.ones(len(gt), "u1")
        n = min(len(gt), len(g), len(worn))
        self.gt, self.gx, self.gy, self.worn = gt[:n], g[:n, 0], g[:n, 1], worn[:n]
        names = (folder / "event.txt").read_text(encoding="utf-8").splitlines() if (folder / "event.txt").is_file() else []
        times = np.fromfile(folder / "event.time", dtype="<u8").astype(np.int64) if (folder / "event.time").is_file() \
            else np.zeros(0, np.int64)
        self.events = list(zip(times[:len(names)].tolist(), names[:len(times)]))
        self.t0 = int(self.ft[0])
        self.duration = (int(self.ft[-1]) - self.t0) / 1e9

    def sec(self, t_ns: int) -> float:
        return (t_ns - self.t0) / 1e9

    def trials(self) -> dict:
        """{n: {start, end, label, bad}} from the T-markers (times in ns)."""
        out = {}
        for t, name in self.events:
            m = re.match(r"T(\d+) (\S+)\s*(.*)", name)
            if not m:
                continue
            n, kind, rest = int(m.group(1)), m.group(2), m.group(3).strip()
            d = out.setdefault(n, {"n": n, "start": None, "end": None, "label": "", "bad": False})
            if kind == "trial_start" and d["start"] is None:
                d["start"], d["label"] = t, rest
            elif kind == "trial_end":
                d["end"] = t
            elif kind == "bad":
                d["bad"] = True
        starts = sorted(d["start"] for d in out.values() if d["start"] is not None)
        for d in out.values():
            if d["start"] is not None and d["end"] is None:      # unfinished: until the next trial (at most 60 s)
                later = [s for s in starts if s > d["start"]]
                d["end"] = min(later[0], d["start"] + 60_000_000_000) if later else d["start"] + 60_000_000_000
        return {n: d for n, d in sorted(out.items()) if d["start"] is not None}

    def gaze_at(self, t_ns: int):
        i = int(np.searchsorted(self.gt, t_ns))
        i = min(max(i, 1), len(self.gt) - 1)
        j = i if abs(self.gt[i] - t_ns) < abs(self.gt[i - 1] - t_ns) else i - 1
        if abs(self.gt[j] - t_ns) > MAX_GAP_NS or not self.worn[j]:
            return None
        x, y = float(self.gx[j]), float(self.gy[j])
        return (x, y) if np.isfinite(x) and np.isfinite(y) else None


def ring(r: int, th: int):
    yy, xx = np.mgrid[-r - th:r + th + 1, -r - th:r + th + 1]
    d = np.hypot(yy, xx)
    m = (d <= r + th / 2) & (d >= r - th / 2)
    return yy[m], xx[m]


DY, DX = ring(RADIUS, THICK)


def draw(img: np.ndarray, x: float, y: float) -> None:
    h, w = img.shape[:2]
    ys, xs = int(round(y)) + DY, int(round(x)) + DX
    ok = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
    img[ys[ok], xs[ok]] = COLOR


def render(rec: Recording, t_from: float, t_to: float, out: Path) -> int:
    """Seconds from the video start -> an MP4 with the gaze circle and the phone's sound. Returns the frame count."""
    t_from, t_to = max(0.0, t_from), min(rec.duration, t_to)
    c = av.open(str(rec.video))
    v = c.streams.video[0]
    v.thread_type = "AUTO"
    tb = v.time_base
    rate = float(v.average_rate) if v.average_rate else 30.0
    c.seek(int(max(t_from - 1.0, 0.0) / tb), stream=v, backward=True, any_frame=False)
    W, H = v.codec_context.width, v.codec_context.height
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{rate:.6f}", "-i", "-",
           "-ss", f"{t_from:.3f}", "-t", f"{t_to - t_from:.3f}", "-i", str(rec.video),
           "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = 0
    try:
        for frame in c.decode(v):
            ts = float(frame.pts * tb)
            if ts < t_from - 1e-3:
                continue
            if ts > t_to:
                break
            img = frame.to_ndarray(format="rgb24")
            g = rec.gaze_at(rec.t0 + int(round(ts * 1e9)))
            if g is not None:
                draw(img, *g)
            p.stdin.write(img.tobytes())
            n += 1
    finally:
        p.stdin.close()
        p.wait()
        c.close()
    if p.returncode != 0:
        raise SystemExit(f"ffmpeg failed for {out.name}")
    return n


def clock(s: float) -> str:
    return f"{int(s // 60):02d}:{s % 60:04.1f}"


def parse_time(x: str) -> float:
    parts = [float(p) for p in x.split(":")]
    return sum(v * 60 ** i for i, v in enumerate(reversed(parts)))


def low_priority() -> None:
    """Below-normal CPU priority (Windows; ffmpeg inherits it), so a live session on this PC keeps its timing."""
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)       # BELOW_NORMAL_PRIORITY_CLASS


def main() -> int:
    low_priority()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="the recording folder copied from the phone")
    ap.add_argument("--list", action="store_true", help="list the trials (T-markers) and their times")
    ap.add_argument("--trials", type=int, nargs="+", help="one clip per trial number")
    ap.add_argument("--all-trials", action="store_true", help="one clip for every trial")
    ap.add_argument("--skip-redone", action="store_true", help="leave out the attempts marked bad (redone)")
    ap.add_argument("--from", dest="t_from", default=None, help="a time range: start (MM:SS or seconds)")
    ap.add_argument("--to", dest="t_to", default=None, help="a time range: end (MM:SS or seconds)")
    ap.add_argument("--full", action="store_true", help="the whole video (about 1 min of work per 2-3 min of video)")
    ap.add_argument("--out", default=None, help='output folder (default "<recording folder>_gaze_clips")')
    a = ap.parse_args()
    folder = Path(a.folder)
    rec = Recording(folder)
    trials = rec.trials()
    if a.list or not (a.trials or a.all_trials or a.t_from or a.full):
        print(f"{folder.name}: {clock(rec.duration)} of video, {len(trials)} trials with markers")
        for n, d in trials.items():
            s, e = rec.sec(d["start"]), rec.sec(d["end"])
            print(f"  T{n:<3d} {d['label']:<26s} {clock(s)} - {clock(e)}  ({e - s:4.1f} s)"
                  + ("   [redone: marked bad]" if d["bad"] else ""))
        return 0
    out_dir = Path(a.out) if a.out else folder.with_name(folder.name + "_gaze_clips")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    if a.trials or a.all_trials:
        pick = list(trials) if a.all_trials else a.trials
        for n in pick:
            d = trials.get(n)
            if d is None:
                print(f"T{n}: no such trial in {folder.name} (see --list)")
                continue
            if a.skip_redone and d["bad"]:
                continue
            name = f"T{n:02d}_" + "_".join(d["label"].split()) + ("_redone" if d["bad"] else "") + ".mp4"
            jobs.append((rec.sec(d["start"]) - PRE, rec.sec(d["end"]) + POST, out_dir / name))
    if a.t_from or a.t_to:
        s = parse_time(a.t_from) if a.t_from else 0.0
        e = parse_time(a.t_to) if a.t_to else rec.duration
        jobs.append((s, e, out_dir / f"{folder.name}_{clock(s).replace(':', 'm')}_{clock(e).replace(':', 'm')}.mp4"))
    if a.full:
        jobs.append((0.0, rec.duration, out_dir / f"{folder.name}_full_with_gaze.mp4"))
    for s, e, out in jobs:
        t0 = time.perf_counter()
        n = render(rec, s, e, out)
        print(f"wrote {out}  ({e - s:.1f} s of video, {n} frames, {time.perf_counter() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
