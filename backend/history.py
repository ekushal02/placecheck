import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import os

ZONE = ZoneInfo(os.getenv("PLACECHECK_TZ", "America/New_York"))
DB = Path(__file__).resolve().parents[1] / "runtime" / "events.sqlite3"


def connect():
    DB.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(DB, timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS events
        (id INTEGER PRIMARY KEY, station TEXT, run TEXT, stamp REAL, item TEXT,
         kind TEXT, quantity INTEGER, remaining INTEGER)""")
    db.execute("CREATE INDEX IF NOT EXISTS by_time ON events(station,stamp)")
    return db


def record(station, run, stamp, events):
    if events:
        with closing(connect()) as db, db:
            db.executemany("INSERT INTO events VALUES(NULL,?,?,?,?,?,?,?)",
                           [(station, run, stamp, *event) for event in events])


def history(station, start, end):
    with closing(connect()) as db:
        rows = db.execute("""SELECT * FROM events WHERE station=? AND stamp>=? AND stamp<?
                             ORDER BY stamp,id""", (station, start, end)).fetchall()
    return [dict(row) for row in rows]


def clock(stamp):
    return datetime.fromtimestamp(stamp, ZONE).strftime("%b %d, %H:%M:%S %Z")


def parse_window(question, start, end):
    q = question.lower()
    relative = re.search(r"last\s+(\d+)\s*(minute|hour)s?", q)
    if relative:
        return end - int(relative[1]) * (60 if relative[2] == "minute" else 3600), end
    token = r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)"
    match = re.search(r"(?:between|from)\s+" + token + r"\s*(?:and|to|-)\s*" + token, q)
    if not match:
        if re.search(r"\b(yesterday|last|between|from|since|before|after)\b|\d+:\d+", q):
            raise ValueError("Set the time range above, or use 'from 5 am to 7 am'.")
        return start, end
    day = datetime.fromtimestamp(start, ZONE)
    def hour(value):
        value = value.strip().replace(" ", "")
        fmt = "%I" if value.endswith(("am", "pm")) else "%H"
        if ":" in value:
            fmt += ":%M"
        if fmt.startswith("%I"):
            fmt += "%p"
        parsed = datetime.strptime(value, fmt)
        return day.replace(hour=parsed.hour, minute=parsed.minute, second=0, microsecond=0)
    first, last = map(hour, match.groups())
    if last < first:
        last += timedelta(days=1)
    return first.timestamp(), last.timestamp()


def answer(question, events, counts, items):
    q = question.lower()
    selected = [name for name in items if re.search(r"\b"+name+r"(?:s|es)?\b", q)]
    if "knives" in q and "knife" not in selected:
        selected.append("knife")
    if not selected:
        return "Name a monitored item, such as spoon, fork, knife or plate."
    responses = []
    for item in selected:
        rows = [e for e in events if e["item"] == item]
        def total(kind):
            return sum(e["quantity"] for e in rows if e["kind"] == kind)
        if re.search(r"\b(used|usage|replaced|replacement|turnover|use)\b", q):
            text = (f"{total('removed')} removed, {total('added')} added, "
                    f"{total('confirmed use')} staff-confirmed uses. Camera counts cannot identify a new utensil or prove use.")
        elif re.search(r"\b(when|timeline|history|what time)\b", q):
            changes = [e for e in rows if e["kind"] != "baseline"]
            text = " · ".join(f"{clock(e['stamp'])} {e['kind']} ×{e['quantity']}" for e in changes[-8:]) or "No recorded change in this interval."
        elif re.search(r"\b(moved|move|movement|shifted|removed|taken|added|placed|returned|picked)\b", q):
            text = f"{total('shifted')} shifted on the table, {total('removed')} removed, {total('added')} added."
        else:
            count = counts.get(item)
            text = "No stable live count available." if count is None else f"{count} currently visible."
        if not rows and "currently visible" not in text:
            text = "No observations recorded for this item in the selected interval. Check the session history."
        responses.append(f"{item.title()} — {text}")
    return "\n\n".join(responses)
