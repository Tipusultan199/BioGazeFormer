"""neon_recording.py -- the eye-tracking video of a live session, recorded on the Neon phone (added 2026-11-06).

live_session.py starts a recording on the phone when the session is READY (the Neon Companion app saves the scene
video, the eye video and the gaze at full quality on the phone), copies every line of the session's events.csv into
that recording as an event ("T12 cue Clock", stamped with the event's own time), and stops and saves the recording
when the session ends. The recording then holds every trial (look-around, cues, deliberation, movement, the arm),
with the trial markers on its timeline in Neon Player and Pupil Cloud.

The video is recorded on the phone, not streamed to the PC: streaming it would load the Wi-Fi and the PC that runs
the real-time decoder. Nothing here may stop or slow the session: every call has a timeout, and any failure is
printed and the session goes on without video.
"""
from __future__ import annotations

import csv
import threading
from pathlib import Path


class NeonRecorder:
    def __init__(self, phone: str, port: int, events: Path, unix_at_start: float, perf_at_start: float, log=print):
        self.phone, self.port, self.events = phone, port, Path(events)
        self.unix0, self.perf0, self.log = unix_at_start, perf_at_start, log
        self.device = None
        self.rec_id = None
        self.recording = False
        self.sent = 0              # events.csv rows already sent as markers
        self.failed = 0
        self._stop = threading.Event()
        self._thread = None

    @staticmethod
    def _call(fn, timeout, *args, **kw):
        """fn(*args) in a thread, so a phone that stops answering cannot hang the session."""
        out = {}

        def run():
            try:
                out["v"] = fn(*args, **kw)
            except Exception as e:  # noqa: BLE001
                out["e"] = e
        t = threading.Thread(target=run, daemon=True, name="neon-call")
        t.start()
        t.join(timeout)
        if t.is_alive():
            raise TimeoutError(f"no answer from the phone within {timeout:.0f} s")
        if "e" in out:
            raise out["e"]
        return out.get("v")

    def start(self) -> str:
        """Connect, start the recording and the marker thread. Returns one line for the operator."""
        try:
            from pupil_labs.realtime_api.simple import Device
            self.device = self._call(Device, 15, self.phone, self.port)
        except Exception as e:  # noqa: BLE001
            self.device = None
            return (f"video: no connection to the phone ({e}); NO video is recorded. To record anyway, press record "
                    "in the Neon Companion app.")
        try:
            self.rec_id = self._call(self.device.recording_start, 15)
            self.recording = True
            msg = f"video: the phone is recording (recording {self.rec_id}); every trial is marked in it"
        except Exception as e:  # noqa: BLE001
            msg = (f"video: the phone did not start a recording ({e}). If it is already recording, the trial markers "
                   "go into that recording; otherwise press record in the Neon Companion app.")
        self._thread = threading.Thread(target=self._tail, daemon=True, name="neon-markers")
        self._thread.start()
        return msg

    # ---- markers
    def _rows(self) -> list:
        """The complete lines of events.csv (a line still being written is left for the next round)."""
        try:
            text = self.events.read_text(encoding="utf-8")
        except (FileNotFoundError, PermissionError, UnicodeDecodeError):
            return []
        lines = text.splitlines(keepends=True)
        if lines and not lines[-1].endswith("\n"):
            lines = lines[:-1]
        return list(csv.DictReader(lines))

    @staticmethod
    def marker(r: dict) -> str:
        """'T12 trial_start A clear Bottle', 'T12 cue Bottle', 'session_start', ..."""
        kind, task, trial = (r.get("kind") or "").strip(), (r.get("task") or "").strip(), (r.get("trial") or "").strip()
        if not trial:
            return kind
        head = f"T{trial} {kind}"
        if kind == "trial_start":
            head += f" {r.get('block', '')} {r.get('type', '')}"
        return f"{head} {task}".strip()

    def _send_new(self) -> None:
        for r in self._rows()[self.sent:]:
            self.sent += 1
            try:
                ts = int((self.unix0 + (float(r["t_perf"]) - self.perf0)) * 1e9)
            except (KeyError, TypeError, ValueError):
                ts = None
            try:
                self._call(self.device.send_event, 5, self.marker(r), event_timestamp_unix_ns=ts)
            except Exception as e:  # noqa: BLE001
                self.failed += 1
                if self.failed == 1:
                    self.log(f"[video] a trial marker did not reach the phone ({e}); the video goes on")

    def _tail(self) -> None:
        while not self._stop.is_set():
            self._send_new()
            self._stop.wait(0.5)
        self._send_new()                                   # the last lines (session_end)

    def stop(self) -> str:
        """Send the last markers, stop and save the recording, disconnect. Returns one line for the operator."""
        if self.device is None:
            return ""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(15)
        msg = ""
        if self.recording:
            try:
                self._call(self.device.recording_stop_and_save, 20)
                msg = (f"video: recording {self.rec_id} saved on the phone ({self.sent} trial markers"
                       + (f", {self.failed} not delivered" if self.failed else "") + "). Copy it from the phone "
                       "(Pupil Cloud or USB) for the trial clips.")
            except Exception as e:  # noqa: BLE001
                msg = (f"video: the recording could not be stopped ({e}): STOP AND SAVE IT IN THE NEON COMPANION "
                       "APP NOW.")
        try:
            self._call(self.device.close, 5)
        except Exception:  # noqa: BLE001
            pass
        return msg
