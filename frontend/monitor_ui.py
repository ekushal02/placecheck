import csv
import io
from pathlib import Path
from frontend.models import select_model
import time
from datetime import datetime, timedelta

import streamlit as st

from backend.history import ZONE, answer, clock, history, parse_window, record
from backend.tableware import ITEMS


def render(monitor, camera_index):
    st.markdown('<h1 class="pc-title">Live table monitor</h1>', unsafe_allow_html=True)
    running = monitor.active()
    if running:
        st.sidebar.caption(f"Active model · {Path(monitor.weights).stem}")
    else:
        weights = select_model("live_model")
    station = st.sidebar.text_input("Table name", "Table 1", disabled=running).strip()
    plates = st.sidebar.checkbox("Estimate plates from round rims", True, disabled=running)
    target = st.sidebar.multiselect("One of each required", ITEMS, ["cup","fork","spoon"])
    if running:
        station = monitor.station
        if st.sidebar.button("Stop monitoring", type="primary"):
            monitor.stop()
            st.rerun()
    elif st.sidebar.button("Start monitoring", type="primary", disabled=not station or camera_index is None):
        monitor.start(station, int(camera_index), plates, weights)
        st.rerun()
    st.sidebar.caption("Keep the camera fixed over one table. Stop monitoring before moving it.")
    if camera_index is None:
        st.info("Live capture needs PLACECHECK_CAMERA_INDEX. You can still search saved table history.")
    if monitor.error:
        st.error(monitor.error)

    @st.fragment(run_every=1 if running else None)
    def dashboard():
        snap = monitor.snapshot
        if monitor.error or (running and not monitor.active()):
            st.error(monitor.error or "Monitoring stopped.")
            if st.button("Return to controls"):
                st.rerun()
            return
        if not running:
            st.info("Monitoring is off. Start a session to see current counts.")
            return
        if not snap:
            st.info("Opening the camera and loading the detector…")
            return
        if time.time() - snap["stamp"] > 10:
            st.warning("Waiting for a fresh frame. Current counts are unavailable.")
            return
        left, right = st.columns([1.5,1])
        with left:
            st.image(snap["image"], use_container_width=True)
            st.caption(f"{station} · {clock(snap['stamp'])} · {snap['device']} · {snap['ms']} ms")
        with right:
            counts = snap["counts"]
            unknown = [k for k in target if k not in counts]
            issues = [f"{k}: {counts[k]} of 1" for k in target if k in counts and counts[k]!=1]
            if unknown:
                st.warning("Review • Waiting for " + ", ".join(unknown))
            elif issues:
                st.info("Adjust • Check " + ", ".join(issues))
            elif target:
                st.success("Ready • Selected counts match")
            st.table([{"Item": k.title(), "Visible":str(counts.get(k,"Checking"))} for k in snap["items"]])
        recent = [r for r in history(station, time.time()-3600, time.time())
                  if r["run"] == monitor.run_id and r["kind"] != "baseline"]
        if recent:
            last_event = recent[-1]
            st.info(f"Latest change · {clock(last_event['stamp'])} · {last_event['item'].title()} "
                    f"· {last_event['kind']} × {last_event['quantity']}")
        if plates:
            st.caption("Rim estimates can include bowls or other round objects. Verify plate counts visually.")
    dashboard()

    if running:
        with st.expander("Record a use you observed"):
            item = st.selectbox("Item used", ITEMS)
            if st.button("Confirm one use"):
                record(station,monitor.run_id,time.time(),[(item,"confirmed use",1,None)])
                st.success("Staff confirmation saved.")
    st.subheader("Ask about this table")
    st.caption("Choose a date and window. Ask about current counts, movement, placements, removals or confirmed use.")
    now = datetime.now(ZONE)
    day_col, start_col, end_col = st.columns(3)
    day = day_col.date_input("Date", now.date())
    begin = start_col.time_input("From", datetime.min.time())
    finish = end_col.time_input("Until", datetime.min.time())
    start = datetime.combine(day, begin, ZONE)
    end = datetime.combine(day, finish, ZONE)
    if end <= start:
        end += timedelta(days=1)
    st.caption(f"{ZONE} · Equal times select 24 hours. Earlier end times cross midnight.")
    with st.form("question"):
        question = st.text_input("Question", placeholder="How many spoons were moved from 5 am to 7 am?")
        submitted = st.form_submit_button("Ask / refresh history")
    first, last = start.timestamp(), end.timestamp()
    if question:
        try:
            anchor = min(last, time.time()) if "last " in question.lower() else last
            first, last = parse_window(question, first, anchor)
        except ValueError:
            st.error("Check the times. Try 'from 5 am to 7 am' or set the controls above.")
            return
    rows = history(station, first, last)
    st.caption(f"{station} · {clock(first)} to {clock(last)} · End time excluded")
    if submitted and question:
        snap = monitor.snapshot
        counts = snap["counts"] if monitor.active() and snap and time.time()-snap["stamp"] < 10 else {}
        st.info(answer(question, rows, counts, ITEMS))
    if not rows:
        st.caption("No recorded events in this interval. Monitoring may have been off.")
        return
    report = [{"Time":clock(r["stamp"]), "Item":r["item"], "Event":r["kind"],
               "Quantity":r["quantity"], "Remaining":r["remaining"], "Session":r["run"][:8]}
              for r in reversed(rows)]
    st.dataframe(report, hide_index=True, use_container_width=True)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(report[0]))
    writer.writeheader()
    writer.writerows(report)
    st.download_button("Download table history",stream.getvalue(),"table_history.csv","text/csv")
