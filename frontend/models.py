"""A single model selector shared by live and still inspection."""
import os
from pathlib import Path
import streamlit as st


def select_model(key):
    default = os.getenv("PLACECHECK_MODEL", "yolov8n.pt")
    choices = {default: "Default · " + Path(default).stem}
    if Path("placecheck_s.pt").is_file():
        choices["placecheck_s.pt"] = "PlaceCheck · fine-tuned"
    if Path("yolov8s.pt").is_file():
        choices["yolov8s.pt"] = "YOLOv8s · pretrained"
    return st.sidebar.selectbox("Detector", list(choices), format_func=choices.get, key=key,
        help="Each detector uses 640 pixels and a 60% counting threshold unless Detailed photo scan is on.")
