"""make_run_sheets.py -- printable run sheets (Excel) for participants of the live experiment.

Each part's plan is drawn exactly as live_session.py draws it (the same draw_plan function, the same seed from the
name, the same counts), so a sheet lists the trials in the order the session will run them; a plan already saved in
Live/subjects/<name>/plan.csv is used as it is. Assumes the participant does the all-sensors part first, with
--practice.

Usage (from the experiment folder):
    ..\\.venv\\Scripts\\python.exe make_run_sheets.py P01             # one participant
    ..\\.venv\\Scripts\\python.exe make_run_sheets.py P01 P02 P03     # one sheet per participant, in one file
Writes Live/run_sheets/Run_sheet_<name>.xlsx (or Run_sheets_<first>_to_<last>.xlsx).
"""
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

PIPE = Path(__file__).resolve().parent          # experiment/
LIVE = PIPE.parent / "Live"
sys.path.insert(0, str(PIPE))
import live_session as LS  # noqa: E402
from run_experiment import FAULT_HOW, PARTICIPANT_BRIEF, SENSORS, Timing, delib_phrase  # noqa: E402

from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

FONT = "Arial"
TYPE = {"clear": "Clear", "rest": "Rest", "delib": "Deliberation", "change": "Change of mind",
        "fault": "Sensor fault", "both": "Deliberation + fault"}
FILL = {"rest": "EDEDED", "delib": "FFF2CC", "change": "FCE4D6", "fault": "F8CBAD", "both": "E4DFEC"}
COLS = [("Trial", 6), ("Part", 11), ("Session trial", 8), ("Block", 12), ("Trial type", 19), ("Clean / fault", 12),
        ("Look between objects?", 11), ("Task", 9), ("Participant hears", 52), ("You do", 50), ("Done", 7),
        ("Notes", 24)]


def seed_of(name: str) -> int:
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)


def draw_for(base: str, part: str, practice: bool):
    name = base + (LS.NOEEG_SUFFIX if part == "noEEG" else "")
    faults = [s for s in SENSORS if s not in LS.PART_DROP[part]]
    return name, LS.draw_plan(seed_of(name), practice, faults, SimpleNamespace(**LS.PARTS[part]), Timing())


def plan_for(base: str, part: str, practice: bool):
    """The plan the session will run: a saved plan.csv if there is one (live_session.py then runs it, e.g. a plan
    copied from another participant; 2026-11-11), else the plan the session will draw from the name."""
    name = base + (LS.NOEEG_SUFFIX if part == "noEEG" else "")
    saved = LIVE / "subjects" / name / "plan.csv"
    if saved.is_file():
        return name, LS.read_plan(saved)
    return draw_for(base, part, practice)


def plan_note(name: str) -> str:
    sj = LIVE / "subjects" / name / "subject.json"
    if sj.is_file():
        import json
        src = json.loads(sj.read_text(encoding="utf-8")).get("plan_from")
        if src:
            return f" (saved plan, the same as {src})"
    return ""


def cap(task: str) -> str:
    return task.capitalize() + "."


def hears(r: dict) -> str:
    seq = ["'Look around.'"]
    if r["fault"]:
        seq.append("(you apply the fault)")
    if r["type"] in ("delib", "both"):
        seq += [f"'{delib_phrase(r['cands'].split('|'))}'", f"'{cap(r['task'])}'"]
    elif r["type"] == "change":
        seq += [f"'{cap(r['first'])}'", f"'Switch to {r['task'].lower()}.'"]
    else:
        seq.append(f"'{cap(r['task'])}'")
    return "  ->  ".join(seq)


def you_do(r: dict) -> str:
    if not r["fault"]:
        return "-"
    on, off = FAULT_HOW[r["fault"]]
    return f"After 'Look around': {on}, then Enter.  After the task: {off}, then Enter."


def rows_of(part_label: str, plan: list, start: int):
    out = []
    for i, r in enumerate(plan, 1):
        block = f"Practice {r['k']}/{r['n']}" if r["block"] == "P" else f"{r['block']} {r['k']}/{r['n']}"
        out.append(([start + i - 1, part_label, i, block, TYPE[r["type"]],
                     f"Fault: {r['fault']}" if r["fault"] else "Clean",
                     "Yes" if r["type"] in ("delib", "both") else "No",
                     r["task"], hears(r), you_do(r), "", ""], r["type"]))
    return out


def lines_needed(text, width: float) -> int:
    """Wrapped lines of `text` in a column of `width` (Arial 10; a little pessimistic, so nothing is cut off)."""
    per_line = max(1, int(width * 1.05))
    n = 0
    for para in str(text).split("\n"):
        words, cur = para.split(" "), 0
        n += 1
        for w in words:
            if cur and cur + 1 + len(w) > per_line:
                n += 1
                cur = len(w)
            else:
                cur += (1 if cur else 0) + len(w)
    return max(1, n)


def style_cell(c, bold=False, size=10, fill=None, wrap=False, color="000000"):
    c.font = Font(name=FONT, bold=bold, size=size, color=color)
    if fill:
        c.fill = PatternFill(start_color=fill, end_color=fill, fill_type="solid")
    c.alignment = Alignment(vertical="top", wrap_text=wrap)


def participant_sheet(wb, base: str):
    n1, p1 = plan_for(base, "all", True)
    n2, p2 = plan_for(base, "noEEG", False)
    ws = wb.create_sheet(base)
    py = r"..\.venv\Scripts\python.exe"
    head = [
        (f"{base}: run sheet ({len(p1) + len(p2)} trials)", True, 14),
        (f"Part 1, all sensors (EEG + EMG + ET), plan '{n1}'{plan_note(n1)}: {LS.plan_counts(p1)}.   "
         f"Part 2, no EEG (EMG + ET), plan '{n2}'{plan_note(n2)}: {LS.plan_counts(p2)}.", False, 10),
        (f"Start part 1:   {py} live_session.py --name {base} --sensors all --phone <IP> --practice", False, 10),
        (f"Start part 2:   {py} live_session.py --name {base} --sensors noEEG --phone <IP>", False, 10),
        (f"Trials (second window):   {py} run_trial.py --loop      Type the name exactly '{base}': the trial order "
         "below comes from it.", False, 10),
        ("After each trial the trial window asks:  Enter = keep the result   |   r = REDO this trial now (the first "
         "result is thrown away; only the redo counts)   |   q = stop.  A redo gets the next session trial number.",
         False, 10),
        ("Keep this sheet (and the operator screen) out of the participant's sight: it lists every task in "
         "advance.", True, 10),
    ]
    for i, (text, bold, size) in enumerate(head, 1):
        style_cell(ws.cell(row=i, column=1, value=text), bold=bold, size=size,
                   color="C00000" if text.startswith("Keep this sheet") else "000000")
    hr = len(head) + 2
    thin = Side(style="thin", color="BFBFBF")
    for j, (name, width) in enumerate(COLS, 1):
        c = ws.cell(row=hr, column=j, value=name)
        style_cell(c, bold=True, fill="D9E1F2", wrap=True)
        c.border = Border(bottom=Side(style="medium", color="808080"))
        ws.column_dimensions[get_column_letter(j)].width = width
    ws.row_dimensions[hr].height = 15 * max(lines_needed(n, w) for n, w in COLS) + 4
    r = hr + 1
    sections = [("Part 1: all sensors (EEG + EMG + ET), practice first", rows_of("All sensors", p1, 1)),
                ("Part 2: no EEG (EMG + ET; EEG not used). End part 1 with q, then start part 2.",
                 rows_of("No EEG", p2, len(p1) + 1))]
    for title, rows in sections:
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=len(COLS))
        style_cell(ws.cell(row=r, column=1, value=title), bold=True, fill="BDD7EE")
        r += 1
        for values, ttype in rows:
            for j, v in enumerate(values, 1):
                c = ws.cell(row=r, column=j, value=v)
                style_cell(c, wrap=j in (5, 9, 10, 12), fill=FILL.get(ttype) if j == 5 else None,
                           bold=j == 8)
                c.border = Border(bottom=thin)
                if j in (1, 3, 6, 7, 8, 11):
                    c.alignment = Alignment(horizontal="center", vertical="top", wrap_text=False)
            n_lines = max(lines_needed(values[j - 1], COLS[j - 1][1]) for j in (5, 9, 10))
            ws.row_dimensions[r].height = 13.5 * n_lines + 3
            r += 1
    ws.freeze_panes = ws.cell(row=hr + 1, column=1)
    ws.print_title_rows = f"{hr}:{hr}"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_LETTER
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_margins.left = ws.page_margins.right = 0.3
    ws.page_margins.top = ws.page_margins.bottom = 0.4
    return len(p1) + len(p2)


def how_to_sheet(wb):
    t = Timing()
    ws = wb.create_sheet("How to read")
    lines = [
        ("How the trials are designed", "h"),
        ("Every trial starts with 'Look around.': the participant looks at different places in the room and on the "
         f"table, hands still, for {t.look[0]}-{t.look[1]} s. This happens in EVERY trial, so the gaze before the "
         "cue says nothing about the task. It is not deliberation.", ""),
        ("Clear: one task name is said ('Fan.'). The participant does it straight away until two low beeps.", ""),
        ("Rest: 'Rest.' is said. The participant stays still. The arm should not move.", ""),
        ("Deliberation (Look between objects? = Yes): 'Look between fan and clock.' The participant looks from one "
         f"object to the other, hands still, for {t.delib[0]}-{t.delib[1]} s after the list, until ONE task name is "
         "said; then does that task.", ""),
        (f"Change of mind: a first task name ('Plant.'), then {t.switch[0]}-{t.switch[1]} s later 'Switch to wave.' "
         "The participant changes to the new task at once.", ""),
        ("Sensor fault: after 'Look around', the screen asks you to apply the fault. Press Enter the moment it is in "
         "place; the task name follows 1 s later. After the task, the screen asks you to remove it; press Enter "
         "when it is restored.", ""),
        ("Deliberation + fault: the fault first, then the deliberation, then the task.", ""),
        (f"After the last cue the participant has {t.move:.0f} s for the task; two low beeps mean stop and hands "
         "back at rest. If the arm starts moving earlier, the remaining cues are skipped.", ""),
        ("After each trial the trial window asks whether to keep the result: Enter = keep it; r = REDO the same "
         "trial now (its first result is thrown away, with its windows, and only the redo counts in the analysis "
         "and the Excel file); q = keep it and stop. After a trial that went wrong (x), r redoes it now and Enter "
         "leaves it for the end of its block. A redo gets the next session trial number, so the rows below it "
         "shift by one in 'Session trial'.", ""),
        ("The faults", "h"),
    ] + [(f"{s}: apply = {FAULT_HOW[s][0]};  remove = {FAULT_HOW[s][1]}.", "") for s in SENSORS] + [
        ("Columns", "h"),
        ("Trial: running number over both parts (1-41 all sensors incl. 8 practice, then the no-EEG part).", ""),
        ("Session trial: the number the session screen shows ('[session trial N]') and the video marker 'TN', as "
         "long as no trial is redone and the session is not restarted (a new session counts from 1 again).", ""),
        ("Block: block letter and position in the block, as run_trial.py shows it ('A 3/13').", ""),
        ("Clean / fault: 'Clean' = all sensors in place; 'Fault: EMG' = you disturb that sensor during the trial.",
         ""),
        ("Done / Notes: for you on the day (tick, and write what went wrong).", ""),
        ("Video", "h"),
        ("With --phone, the Neon phone records the whole session from READY to q. Every trial is marked in the "
         "recording as 'T<session trial> trial_start <block> <type> <task>', followed by its cues. Check phone "
         "storage and battery before the session, and always end with q.", ""),
        ("Read this to the participant once (the session also shows it)", "h"),
    ] + [(line.strip(), "") for line in PARTICIPANT_BRIEF.splitlines()[1:]]
    ws.column_dimensions["A"].width = 140
    for i, (text, kind) in enumerate(lines, 1):
        c = ws.cell(row=i, column=1, value=text)
        style_cell(c, bold=kind == "h", size=12 if kind == "h" else 10, wrap=True)
        ws.row_dimensions[i].height = (22 if kind == "h" else 13.5 * lines_needed(text, 140) + 3)
    ws.page_setup.orientation = "landscape"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0


def main():
    names = sys.argv[1:]
    if not names:
        raise SystemExit(__doc__)
    wb = Workbook()
    wb.remove(wb.active)
    for n in names:
        print(f"{n}: {participant_sheet(wb, n)} trials")
    how_to_sheet(wb)
    out_dir = LIVE / "run_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (f"Run_sheet_{names[0]}.xlsx" if len(names) == 1 else
                     f"Run_sheets_{names[0]}_to_{names[-1]}.xlsx")
    wb.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
