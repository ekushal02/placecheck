from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
import streamlit as st
from ultralytics import YOLO

from backend.detector import detect
from backend.rules import ACCEPTED, assess


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


st.title("PlaceCheck")
st.write("Check one place setting for one cup, one fork and one spoon.")
upload = st.file_uploader("Overhead photo", type=["png", "jpg", "jpeg"])
if upload is None:
    st.stop()
try:
    photo = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
    st.error("This image could not be opened. Try another JPG or PNG.")
    st.stop()
visible = st.checkbox("I can see the entire setting clearly.", key=upload.file_id)
if st.button("Analyze"):
    try:
        boxes = detect(load_model(), photo)
    except Exception as exc:
        st.error(f"Analysis failed. Check the model installation and retry. {exc}")
        st.stop()
    status, actions, counts = assess(boxes, visible)
    st.subheader(status)
    for action in actions:
        st.write(action)
    st.table([{"Item": name, "Expected": 1, "Detected": count} for name, count in counts.items()])
    draw = ImageDraw.Draw(photo)
    for box in boxes:
        color = "green" if box.confidence >= ACCEPTED else "orange"
        draw.rectangle(box.box, outline=color, width=4)
        draw.text(box.box[:2], f"{box.label} {box.confidence:.2f}", fill="white",
                  stroke_width=2, stroke_fill="black")
st.image(photo)
