"""realtime_intent.py -- start the live intent decoder (see realtime_app.py for how it works).

    python realtime_intent.py                                   # live: iMotions + Neon glasses
    python realtime_intent.py --replay-export <iMotions export>.csv
    python realtime_intent.py --simulate ../Live/sessions/<session>     # a recorded session, no sensors

This file stays tiny on purpose. The stream reader runs in a second process, and on
Windows a new process re-imports the script that started it; keeping the heavy
imports (torch, pandas, the preprocessing notebooks) out of this file is what lets
the stream process start in a second instead of ~40 s.
"""
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from realtime_app import main
    main()
