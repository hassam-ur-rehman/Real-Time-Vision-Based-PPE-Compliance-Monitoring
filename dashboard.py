"""Local dashboard: table of alerts with the blurred snapshot, timestamp, zone and track id.

Start it (it listens on 127.0.0.1 ONLY, so only this computer can open it, and it needs no internet):
  streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501

It reads alerts/alerts.jsonl and the blurred snapshots. It never shows or stores raw video.
"""
import argparse
import sys
import time
from datetime import datetime, timedelta

import streamlit as st

from ppe.pipeline import load_config
from ppe.privacy import filter_alerts

TYPES = ["missing_helmet", "missing_vest"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    cfg = load_config(ap.parse_known_args(sys.argv[1:])[0].config)
    st.set_page_config(page_title="PPE alerts", layout="wide")
    st.title("PPE compliance alerts")
    st.caption(f"Local only. Snapshots are blurred. Alerts older than {cfg['privacy']['retention_days']} days are "
               "removed by: python run.py --purge --apply")
    with st.sidebar:
        types = st.multiselect("Violation type", TYPES, default=TYPES)
        hours = st.selectbox("Time range", ["last hour", "last 24 hours", "last 7 days", "all"], index=1)
        refresh = st.number_input("Auto refresh (seconds, 0 = off)", min_value=0, max_value=600, value=0)
    back = {"last hour": 1, "last 24 hours": 24, "last 7 days": 168}.get(hours)
    rows = filter_alerts(cfg["alerts"]["jsonl"], types, datetime.now() - timedelta(hours=back) if back else None)
    st.metric("Alerts shown", len(rows))
    if not rows:
        st.info("No alerts in this range.")
    for c, t in zip(st.columns([2, 2, 2, 1, 2]), ["Snapshot", "Time", "Zone", "Track", "Type"]):
        c.markdown(f"**{t}**")
    for r in rows[:200]:
        c = st.columns([2, 2, 2, 1, 2])
        if r["snapshot_exists"]:
            c[0].image(r["snapshot"], width=160)
        else:
            c[0].write("(snapshot removed)")
        c[1].write(r["timestamp"].replace("T", " "))
        c[2].write(r.get("zone", ""))
        c[3].write(r.get("track_id", ""))
        c[4].write(r.get("violation_type", ""))
    if refresh:
        time.sleep(refresh)
        st.rerun()


main()
