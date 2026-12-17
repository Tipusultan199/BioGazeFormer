"""Put a window on one side of a screen, also a window the mouse cannot resize (NIC2 has no resize border).

    ..\\.venv\\Scripts\\python.exe place_window.py --list          the screens and the NIC2 windows; moves nothing
    ..\\.venv\\Scripts\\python.exe place_window.py                 NIC2 on the left half of its screen
    ..\\.venv\\Scripts\\python.exe place_window.py --side right    the right half
    ..\\.venv\\Scripts\\python.exe place_window.py --screen 2      on screen 2 (numbers from --list)
    ..\\.venv\\Scripts\\python.exe place_window.py --width 0.33    a third of the screen's width

Only the window is moved and resized; the program itself (for NIC2: the EEG stream) is not touched.
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import sys
from datetime import datetime

import psutil

u32 = ctypes.WinDLL("user32", use_last_error=True)
dwm = ctypes.WinDLL("dwmapi")
try:                                              # real pixels on every screen
    u32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    u32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except (AttributeError, OSError):
    u32.SetProcessDPIAware()

WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
MONITORENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HMONITOR, wt.HDC, ctypes.POINTER(wt.RECT), wt.LPARAM)


class MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT), ("dwFlags", wt.DWORD)]


u32.EnumWindows.argtypes = [WNDENUMPROC, wt.LPARAM]
u32.EnumDisplayMonitors.argtypes = [wt.HDC, ctypes.POINTER(wt.RECT), MONITORENUMPROC, wt.LPARAM]
u32.GetMonitorInfoW.argtypes = [wt.HMONITOR, ctypes.POINTER(MONITORINFO)]
u32.MonitorFromWindow.argtypes = [wt.HWND, wt.DWORD]
u32.MonitorFromWindow.restype = wt.HMONITOR
u32.GetWindow.argtypes = [wt.HWND, ctypes.c_uint]
u32.GetWindow.restype = wt.HWND
u32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
u32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
u32.GetWindowTextLengthW.argtypes = [wt.HWND]
u32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
u32.IsWindowVisible.argtypes = u32.IsIconic.argtypes = u32.IsZoomed.argtypes = [wt.HWND]
u32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
u32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
dwm.DwmGetWindowAttribute.argtypes = [wt.HWND, wt.DWORD, ctypes.c_void_p, wt.DWORD]


def _t(r: wt.RECT):
    return r.left, r.top, r.right, r.bottom


# The window's rectangle, with the invisible borders Windows adds.
def window_rect(h):
    r = wt.RECT()
    u32.GetWindowRect(h, ctypes.byref(r))
    return _t(r)


# The rectangle one sees (without the invisible borders).
def frame_rect(h):
    r = wt.RECT()
    if dwm.DwmGetWindowAttribute(h, 9, ctypes.byref(r), ctypes.sizeof(r)) != 0:   # 9 = DWMWA_EXTENDED_FRAME_BOUNDS
        return window_rect(h)
    return _t(r)


# The screens: the main one first, then from left to right. Each: (handle, whole rect, usable rect, main?).
def screens():
    out = []

    def cb(hmon, hdc, prc, lp):
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(mi)
        u32.GetMonitorInfoW(hmon, ctypes.byref(mi))
        out.append((hmon, _t(mi.rcMonitor), _t(mi.rcWork), bool(mi.dwFlags & 1)))
        return True

    u32.EnumDisplayMonitors(None, None, MONITORENUMPROC(cb), 0)
    out.sort(key=lambda s: (not s[3], s[1][0]))
    return out


# The main windows (visible, with a title, not owned by another window) of every process called exe.
def windows(exe: str):
    found = []

    def cb(h, lp):
        if not u32.IsWindowVisible(h) or u32.GetWindow(h, 4):     # 4 = GW_OWNER: dialogs and tool windows
            return True
        pid = wt.DWORD()
        u32.GetWindowThreadProcessId(h, ctypes.byref(pid))
        try:
            p = psutil.Process(pid.value)
            if p.name().lower() != exe.lower():
                return True
            started = datetime.fromtimestamp(p.create_time())
        except psutil.Error:
            return True
        n = u32.GetWindowTextLengthW(h)
        buf = ctypes.create_unicode_buffer(n + 1)
        u32.GetWindowTextW(h, buf, n + 1)
        if buf.value:
            found.append(dict(h=h, pid=pid.value, started=started, title=buf.value,
                              minimized=bool(u32.IsIconic(h)), maximized=bool(u32.IsZoomed(h))))
        return True

    u32.EnumWindows(WNDENUMPROC(cb), 0)
    return found


# Which screen number (1, 2, ...) a window is on.
def screen_of(h, scr) -> int:
    hm = u32.MonitorFromWindow(h, 2)                            # 2 = the nearest screen
    return next((i for i, s in enumerate(scr, 1) if s[0] == hm), 1)


def size_text(r) -> str:
    return f"{r[2] - r[0]} x {r[3] - r[1]} at ({r[0]}, {r[1]})"


# Restores the window (if minimized or maximized), then puts its visible frame on the given part of the screen.
def place(h, work, side: str, width: float):
    left, top, right, bottom = work
    w = round((right - left) * width)
    x0, x1 = (left, left + w) if side == "left" else (right - w, right)
    for _ in range(2):                                          # minimized from maximized: the 1st restore maximizes
        if u32.IsIconic(h) or u32.IsZoomed(h):
            u32.ShowWindow(h, 9)                                # 9 = SW_RESTORE
    wl, wtop, wr, wb = window_rect(h)                           # invisible borders: window rect minus frame
    fl, ft, fr, fb = frame_rect(h)
    ok = u32.SetWindowPos(h, None, x0 - (fl - wl), top - (ft - wtop), (x1 - x0) + (fl - wl) + (wr - fr),
                          (bottom - top) + (ft - wtop) + (wb - fb), 0x0004 | 0x0040)   # NOZORDER | SHOWWINDOW
    if not ok:
        raise OSError(ctypes.get_last_error(), "SetWindowPos refused")
    return (x0, top, x1, bottom), frame_rect(h)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default="NIC2.exe", help="the program whose window to move (default NIC2.exe)")
    ap.add_argument("--side", choices=("left", "right"), default="left")
    ap.add_argument("--width", type=float, default=0.5, help="share of the screen's width, 0.2-1 (default 0.5)")
    ap.add_argument("--screen", type=int, default=None, help="screen number from --list (default: the window's own)")
    ap.add_argument("--pid", type=int, default=None, help="which one, if the program runs more than once")
    ap.add_argument("--list", action="store_true", help="show the screens and the windows; move nothing")
    a = ap.parse_args()

    scr = screens()
    wins = windows(a.exe)
    print("screens:")
    for i, (_, mon, work, main_) in enumerate(scr, 1):
        print(f"  {i}  {'main ' if main_ else '     '} {mon[2] - mon[0]} x {mon[3] - mon[1]}"
              f"   usable {size_text(work)}")
    print(f"{a.exe} windows:")
    for w in wins:
        state = "minimized" if w["minimized"] else ("maximized, " if w["maximized"] else "") + \
            f"{size_text(frame_rect(w['h']))} on screen {screen_of(w['h'], scr)}"
        print(f"  pid {w['pid']:<6} started {w['started']:%Y-%m-%d %H:%M}  '{w['title']}'  {state}")
    if not wins:
        print(f"  none: is {a.exe} open?")
        return 1
    if len({w["pid"] for w in wins}) > 1:
        print(f"WARNING: {a.exe} is running {len({w['pid'] for w in wins})} times. Keep only one"
              + (": iMotions reads the EEG of one of them, so the cap must be connected in that one." if
                 a.exe.lower() == "nic2.exe" else "."))
    if a.list:
        return 0

    if a.pid is not None:
        pick = [w for w in wins if w["pid"] == a.pid]
    else:
        pick = [w for w in wins if not w["minimized"]] or wins
    if len(pick) != 1:
        print(f"which window? run it again with --pid (one of {sorted({w['pid'] for w in pick})})")
        return 1
    if not 0.2 <= a.width <= 1.0:
        print("--width must be between 0.2 and 1")
        return 1
    k = a.screen if a.screen is not None else screen_of(pick[0]["h"], scr)
    if not 1 <= k <= len(scr):
        print(f"--screen must be 1..{len(scr)}")
        return 1
    try:
        want, got = place(pick[0]["h"], scr[k - 1][2], a.side, a.width)
    except OSError as e:
        print(f"Windows refused the move ({e}). If {a.exe} runs as administrator, run this from an administrator "
              "PowerShell.")
        return 1
    print(f"moved pid {pick[0]['pid']} to the {a.side} of screen {k}: {size_text(got)}")
    if (got[2] - got[0], got[3] - got[1]) != (want[2] - want[0], want[3] - want[1]):
        print(f"  (asked for {size_text(want)}: the program keeps its own minimum size)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
