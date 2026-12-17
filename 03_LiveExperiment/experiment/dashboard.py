"""dashboard.py -- live browser view of the decoder, for demos and recording.

Start it in a third terminal, any time before or during a session:

    python dashboard.py

then open http://localhost:8770 . It follows whichever live session is newest,
so it can be started before or after live_session.py.

It reads the session's windows.csv, trials.csv and (when run_experiment.py runs
the protocol) events.csv, and pushes each new row to the browser over server-sent
events. The decoder is not touched -- if this process dies the session is
unaffected, which is why the view is a reader rather than a hook inside
realtime_app. The only thing computed here is which task each simulated robot
policy executed in each trial (from the robot_* columns of windows.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PIPE = Path(__file__).resolve().parent
SESSIONS = PIPE.parent / "Live" / "sessions"
PAGE = PIPE / "dashboard.html"

WINDOW_KEEP = 240          # ~60 s of history at 4 Hz
EVENT_KEEP = 2000          # protocol events (a full session has ~600)
SENSOR_R_MIN = 0.2         # same rule as realtime_app.cause_of: a present sensor below this is unreliable
POLICIES = ("cause_aware", "conf_only", "always_act")   # policies.POLICIES (not imported: keep this reader light)


def cause_kind(cause) -> str:
    """realtime_app's cause text -> one of clear / intent / sensor / nosignal / none."""
    c = str(cause or "")
    if not c:
        return "none"
    if c.startswith("no usable"):
        return "nosignal"
    if c.startswith("sensor problem"):
        return "sensor"
    if c.startswith("intent"):
        return "intent"
    return "clear"


class SessionStats:
    """Whole-session aggregates (the browser only keeps the last minute of windows)."""

    def __init__(self) -> None:
        self.n = 0
        self.cause = {k: 0 for k in ("clear", "intent", "sensor", "nosignal", "none")}
        self.present = {m: 0 for m in ("EEG", "EMG", "ET")}
        self.unreliable = {m: 0 for m in ("EEG", "EMG", "ET")}
        self.lags: list[float] = []
        self.first_t = self.last_t = None

    def add(self, row: dict) -> None:
        self.n += 1
        self.cause[cause_kind(row.get("cause"))] += 1
        gone = str(row.get("missing") or "")
        for m in ("EEG", "EMG", "ET"):
            r = row.get(f"r_{m}")
            if m in gone or not isinstance(r, float):
                continue
            self.present[m] += 1
            self.unreliable[m] += int(r < SENSOR_R_MIN)
        lag = row.get("latency_s")
        if isinstance(lag, float):
            self.lags.append(lag)
        t = row.get("decoded_at_s")
        if isinstance(t, float):
            self.first_t = t if self.first_t is None else self.first_t
            self.last_t = t

    def summary(self) -> dict:
        lags = sorted(self.lags)
        span = (self.last_t - self.first_t) if self.first_t is not None else 0.0
        return {"n": self.n, "cause": dict(self.cause),
                "unreliable_pct": {m: (100.0 * self.unreliable[m] / self.present[m]) if self.present[m] else None
                                   for m in self.present},
                "present_pct": {m: (100.0 * self.present[m] / self.n) if self.n else None for m in self.present},
                "lag_median": lags[len(lags) // 2] if lags else None,
                "lag_p95": lags[int(0.95 * (len(lags) - 1))] if lags else None,
                "rate": (self.n / span) if span > 0 else None, "minutes": span / 60.0}


def newest_session() -> Path | None:
    """The most recent real session folder, ignoring the parked test folders."""
    if not SESSIONS.exists():
        return None
    live = [p for p in SESSIONS.iterdir() if p.is_dir() and not p.name.startswith("_")]
    return max(live, key=lambda p: p.stat().st_mtime) if live else None


def _num(value: str):
    """CSV cell -> float, int-like or None; the decoder writes '' for absent fields."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return value


class Feed:
    """Follows the newest session's CSVs and fans new rows out to browsers."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.subs: list[queue.Queue] = []
        self.windows: deque = deque(maxlen=WINDOW_KEEP)
        self.trials: list[dict] = []
        self.events: deque = deque(maxlen=EVENT_KEEP)
        self.stats = SessionStats()
        self.session: Path | None = None
        self.offsets: dict[str, int] = {}
        self.headers: dict[str, list[str]] = {}
        self.robot: dict[int, dict] = {}       # trial -> what each policy did in it

    def _track_robot(self, row: dict) -> None:
        """First task each policy executed in the window's trial, and whether the cause-aware robot stopped."""
        t = row.get("trial")
        if not isinstance(t, float):
            return
        d = self.robot.setdefault(int(t), {})
        if row.get("robot_cause_aware"):
            d["seen"] = True                    # this decoder logs robot commands (absent before 2026-10-11)
        for p in POLICIES:
            if row.get(f"robot_{p}") == "ACT" and p not in d:
                d[p] = str(row.get(f"robot_{p}_task") or "")
        cmd = row.get("robot_cause_aware")
        if cmd in ("STOP", "HOLD"):
            d[f"cause_aware_{cmd.lower()}"] = d.get(f"cause_aware_{cmd.lower()}", 0) + 1

    # ---------------------------------------------------------------- fan-out
    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        with self.lock:
            self.subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.subs:
                self.subs.remove(q)

    def publish(self, event: dict) -> None:
        with self.lock:
            dead = []
            for q in self.subs:
                try:
                    q.put_nowait(event)
                except queue.Full:
                    dead.append(q)          # a browser that stopped reading
            for q in dead:
                self.subs.remove(q)

    def snapshot(self) -> dict:
        with self.lock:
            return {"type": "snapshot",
                    "session": self.session.name if self.session else None,
                    "windows": list(self.windows),
                    "trials": list(self.trials),
                    "events": list(self.events),
                    "stats": self.stats.summary()}

    # ----------------------------------------------------------------- tailing
    def _read_new(self, path: Path) -> list[dict]:
        key = str(path)
        if not path.exists():
            return []
        try:
            with path.open("r", newline="", encoding="utf-8", errors="replace") as fh:
                if key not in self.headers:
                    header = fh.readline()
                    if not header.endswith("\n"):       # header still being written
                        return []
                    self.headers[key] = next(csv.reader([header]))
                    self.offsets[key] = fh.tell()
                fh.seek(self.offsets[key])
                text = fh.read()
                # only whole lines; a partial last line is left for the next pass
                cut = text.rfind("\n")
                if cut < 0:
                    return []
                self.offsets[key] += len(text[:cut + 1].encode("utf-8"))
                rows = list(csv.reader(text[:cut].splitlines()))
        except OSError:
            return []
        names = self.headers[key]
        return [{k: _num(v) for k, v in zip(names, r)} for r in rows if len(r) == len(names)]

    def run(self) -> None:
        while True:
            found = newest_session()
            if found is not None and found != self.session:
                self.session = found
                self.offsets.clear()
                self.headers.clear()
                with self.lock:
                    self.windows.clear()
                    self.trials.clear()
                    self.events.clear()
                    self.robot.clear()
                    self.stats = SessionStats()
                self.publish({"type": "session", "session": found.name})
            if self.session is not None:
                # events first: a cue logged just before a window must be known when the window is drawn
                for row in self._read_new(self.session / "events.csv"):
                    with self.lock:
                        self.events.append(row)
                    self.publish({"type": "event", "row": row})
                rows = self._read_new(self.session / "windows.csv")
                for i, row in enumerate(rows):
                    with self.lock:
                        self.windows.append(row)
                        self.stats.add(row)
                        self._track_robot(row)
                    # session stats ride on the last row of each batch (cheap; at most ~4 per second)
                    self.publish({"type": "window", "row": row,
                                  **({"stats": self.stats.summary()} if i == len(rows) - 1 else {})})
                for row in self._read_new(self.session / "trials.csv"):
                    with self.lock:
                        t = row.get("trial")
                        robot = self.robot.get(int(t), {}) if isinstance(t, float) else {}
                        row = {**row, **{f"robot_{k}": v for k, v in robot.items()}}
                        self.trials.append(row)
                    self.publish({"type": "trial", "row": row})
            time.sleep(0.12)


FEED = Feed()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:       # keep the terminal readable
        pass

    def handle(self) -> None:
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass                                # a browser tab was closed

    def do_GET(self) -> None:
        if self.path.startswith("/events"):
            self._events()
        elif self.path in ("/", "/index.html"):
            self._page()
        else:
            self.send_error(404)

    def _page(self) -> None:
        try:
            body = PAGE.read_bytes()
        except OSError:
            self.send_error(500, "dashboard.html is missing")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _events(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = FEED.subscribe()
        try:
            self._send(FEED.snapshot())
            while True:
                try:
                    self._send(q.get(timeout=10))
                except queue.Empty:
                    self.wfile.write(b": keep-alive\n\n")   # keeps proxies and tabs awake
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            FEED.unsubscribe(q)

    def _send(self, event: dict) -> None:
        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
        self.wfile.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-open", action="store_true", help="do not open a browser")
    a = ap.parse_args()

    threading.Thread(target=FEED.run, name="feed", daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://localhost:{a.port}"
    print(f"[dashboard] {url}   (Ctrl+C to stop)", flush=True)
    found = newest_session()
    print(f"[dashboard] following: {found.name if found else 'no session yet -- start one'}",
          flush=True)
    if not a.no_open:
        threading.Timer(0.6, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[dashboard] stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
