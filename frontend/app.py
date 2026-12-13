import csv
import io
import os
import uuid
from html import escape
from pathlib import Path
from time import perf_counter

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps
import streamlit as st
from ultralytics import YOLO

from backend.detector import detect
from backend.rules import ACCEPTED, assess
from backend.station import hardware_name
from backend.monitor import Monitor
from frontend.monitor_ui import render


def conflicting_labels(boxes):
    """Find different classes that cover almost the same area."""
    pairs = set()
    for i, first in enumerate(boxes):
        x1, y1, x2, y2 = first.box
        for second in boxes[i+1:]:
            if first.label == second.label:
                continue
            a, b, c, d = second.box
            overlap = max(0, min(x2,c)-max(x1,a)) * max(0, min(y2,d)-max(y1,b))
            union = (x2-x1)*(y2-y1) + (c-a)*(d-b) - overlap
            if union > 0 and overlap / union >= 0.70:
                pairs.add(tuple(sorted((first.label, second.label))))
    return sorted(pairs)


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


st.set_page_config(page_title="PlaceCheck | Inspection desk", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root{--ink:#182432;--secondary:#47586b;--line:#d7dfe7;--blue:#235dba}
.stApp,[data-testid="stMain"]{background:#f5f7fa;color:var(--ink)}
.stApp,.stApp p,.stApp label,.stApp button,.stApp input,.stApp h1,.stApp h2,.stApp h3,.pc-brand,.pc-item{font-family: "Source Sans Pro","Source Sans 3",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
.block-container{max-width:1230px;padding:3.4rem clamp(1.2rem,3.5vw,3.5rem) 3rem}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:white;color:var(--ink);border-right:1px solid var(--line)}
[data-testid="stSidebarUserContent"]{padding-top:1.25rem}
.pc-brand{display:flex;align-items:center;gap:10px;font-size:23px;font-weight:700;letter-spacing:-.7px;margin-bottom:10px;color:var(--ink)}
.pc-mark{display:grid;place-items:center;background:#235dba;color:white;width:33px;height:33px;border-radius:9px;font-size:22px}
.pc-title{font-size:clamp(28px,3vw,38px)!important;font-weight:650!important;letter-spacing:-1.2px!important;line-height:1.15!important;margin:0!important;padding:0 0 15px!important;color:var(--ink)!important;border-bottom:1px solid var(--line)}
.pc-result{--tone:#17624d;background:white;border:1px solid var(--line);border-left:4px solid var(--tone);border-radius:9px;padding:16px 22px;margin:8px 0}
.pc-result.adjust{--tone:#8a490f}.pc-result.review{--tone:#53539d}
.pc-state{display:inline-block;font-size:13px;font-weight:700;color:var(--tone);margin-bottom:3px}
.pc-result h2{font-size:clamp(20px,2.2vw,27px)!important;font-weight:650!important;line-height:1.22!important;color:var(--ink)!important;letter-spacing:-.5px!important;padding:0!important;margin:0!important}
.pc-result p{font-size:16px;line-height:1.42;color:var(--secondary);margin:6px 0 0}
.pc-summary{margin:8px 0 0;color:var(--secondary);font-size:15px}
.pc-list{background:white;border:1px solid var(--line);border-radius:10px;padding:0 15px}
.pc-item{display:grid;grid-template-columns:1fr auto;gap:3px 12px;padding:13px 0;color:var(--ink);border-bottom:1px solid var(--line)}
.pc-item:last-child{border:0}.pc-item strong{font-size:16px;font-weight:650}.pc-item b{font-size:19px;font-variant-numeric:tabular-nums}.pc-item small{grid-column:1/-1;font-size:14px;color:var(--secondary)}.pc-item em{font-size:13px;font-weight:400;color:var(--secondary);font-style:normal}
[data-testid="stImage"] img{border-radius:9px}
[data-testid="stBaseButton-primary"]{background:#235dba!important;color:white!important;border-color:#235dba!important}
[data-testid="stSidebar"] [role="radiogroup"]{gap:3px}
[data-testid="stSidebar"] [role="radiogroup"] label{border-radius:6px;padding:6px 8px;margin:0}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#eaf1fc}
</style>
""", unsafe_allow_html=True)
st.sidebar.markdown('<div class="pc-brand"><span class="pc-mark" aria-hidden="true">✓</span>PlaceCheck</div>', unsafe_allow_html=True)
@st.cache_resource
def shared_monitor():
    return Monitor()


monitor = shared_monitor()
mode = st.sidebar.selectbox("Workspace", ["Single inspection", "Live table monitor"])
if mode == "Live table monitor":
    camera = st.session_state.pop("preview_camera", None)
    if camera is not None:
        camera.release()
    for key in ("preview_frame", "station_photo", "inspection", "camera_failed"):
        st.session_state.pop(key, None)
    render(monitor, os.getenv("PLACECHECK_CAMERA_INDEX"))
    st.stop()
if monitor.active():
    st.sidebar.info("Live monitoring is running. Stop it in Live table monitor to use the USB camera here.")
st.sidebar.caption("One cup, one fork, one spoon")
st.markdown('<h1 class="pc-title">Station inspection</h1>', unsafe_allow_html=True)
sources = ["Upload photo", "Browser camera", "Try an example"]
camera_index = os.getenv("PLACECHECK_CAMERA_INDEX")
if camera_index is not None and not monitor.active():
    sources.insert(0, "Station USB camera")
source = st.sidebar.radio("Choose your photo source", sources, horizontal=False,
                  help="Station USB camera uses the camera plugged into the server. Browser camera uses this device.")
photo = None
def close_preview():
    camera = st.session_state.pop("preview_camera", None)
    if camera is not None:
        camera.release()
    st.session_state.pop("preview_frame", None)


@st.fragment(run_every=0.25)
def live_preview():
    camera = st.session_state.get("preview_camera")
    if camera is None:
        camera = cv2.VideoCapture(int(camera_index), cv2.CAP_V4L2)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        st.session_state.preview_camera = camera
    ok, frame = camera.read() if camera.isOpened() else (False, None)
    if not ok or frame is None:
        close_preview()
        st.session_state.camera_failed = True
        st.rerun()
    current = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    st.image(current, caption="Live station camera", width=550)
    previous = st.session_state.get("preview_frame")
    if st.button("Capture", type="primary") and previous is not None:
        st.session_state.station_photo = (uuid.uuid4().hex, previous)
        close_preview()
        st.rerun()
    st.session_state.preview_frame = current


if source != "Station USB camera":
    st.session_state.pop("camera_failed", None)
    close_preview()
    st.session_state.pop("station_photo", None)

if source == "Station USB camera":
    if "station_photo" in st.session_state:
        photo_id, photo = st.session_state.station_photo
        photo = photo.copy()
        if st.button("Retake photo"):
            st.session_state.pop("station_photo")
            st.session_state.pop("inspection", None)
            st.rerun()
    elif st.session_state.get("camera_failed"):
        st.warning(f"No frame from /dev/video{camera_index}. Check the USB connection and close other camera previews.")
        if st.button("Retry station camera"):
            st.session_state.pop("camera_failed")
            st.rerun()
    else:
        live_preview()
elif source == "Try an example":
    path = Path(__file__).resolve().parents[1] / "data/coco/000000463527.jpg"
    photo_id = path.name
    photo = Image.open(path).convert("RGB")
else:
    if source == "Browser camera":
        upload = st.camera_input("Photograph the entire setting from above")
    else:
        upload = st.sidebar.file_uploader("Choose a JPG or PNG of one setting", type=["png", "jpg", "jpeg"])
    if upload is not None:
        photo_id = upload.file_id
        try:
            photo = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
        except (OSError, ValueError, ImportError, Image.DecompressionBombError):
            st.error("This image could not be opened. Try another JPG or PNG.")
if photo is None:
    if source == "Upload photo":
        st.info("Choose a photo in the sidebar to inspect a setting, or select Try an example.")
        example = Path(__file__).resolve().parents[1] / "data/coco/000000463527.jpg"
        if example.exists():
            st.image(str(example), caption="Example inspection input · COCO validation image", width=570)
    st.session_state.pop("inspection", None)
    st.stop()

preview_slot = st.empty()
visible = st.sidebar.checkbox("I can see the entire setting clearly.", key=photo_id, help="Leave unchecked if an item may be outside the frame.")
key = (source, photo_id, visible)
if st.session_state.get("inspection", {}).get("key") != key:
    st.session_state.pop("inspection", None)
if st.sidebar.button("Check this setting", type="primary"):
    try:
        with st.spinner("Checking the photo…"):
            model = load_model()
            start = perf_counter()
            boxes = detect(model, photo)
            elapsed = perf_counter() - start
            status, actions, counts = assess(boxes, visible)
            st.session_state.inspection = dict(key=key, boxes=boxes, status=status, actions=actions,
                                                counts=counts, seconds=elapsed, device=str(model.predictor.device))
    except Exception as exc:
        st.session_state.pop("inspection", None)
        st.error(f"Inspection failed. Check the model installation and retry. {exc}")
result = st.session_state.get("inspection")
if not result:
    preview_slot.image(photo, caption="Check that the full setting fits in the frame.", width=460)
    st.stop()
status = result["status"]
actions = result["actions"]
headline = actions[0]
rest = "".join(f"<p>{escape(action)}</p>" for action in actions[1:])
st.markdown(f'<section class="pc-result {status.lower()}"><span class="pc-state">{status}</span>'
            f'<h2>{escape(headline)}</h2>{rest}</section>', unsafe_allow_html=True)
cards = []
for name, count in result["counts"].items():
    if status == "Review":
        detail = "Verify in photo"
    elif count == 1:
        detail = "On target"
    elif count == 0:
        detail = "Check missing item"
    else:
        detail = f"Check {count - 1} extra"
    cards.append(f'<div class="pc-item"><strong>{name.title()}</strong><b>{count} <em>/ 1</em></b>'
                 f'<small>{detail}</small></div>')
preview, panel = st.columns([1.6, 1], gap="medium")
with panel:
    if result:
        st.subheader("Item checklist")
        st.markdown('<div class="pc-list">' + "".join(cards) + "</div>", unsafe_allow_html=True)
        matched = sum(count == 1 for count in result["counts"].values())
        st.caption(f"{matched} of 3 item types match the expected count.")
        for left, right in conflicting_labels(result["boxes"]):
            st.warning(f"The {left} and {right} labels overlap in the photo. Check whether both boxes point to the same object before moving an item.")
        with st.expander("Inspection details"):
            st.table([{"Item": k.title(), "Expected": 1, "Detected": v} for k,v in result["counts"].items()])
            st.write(f"Computer: {hardware_name()}")
            st.write(f"Inference device: {result['device']} · Detection time: {result['seconds']:.3f} s")
            if result["boxes"]:
                st.dataframe([{"Item": b.label, "Confidence": f"{b.confidence:.1%}",
                               "Counted": b.confidence >= ACCEPTED} for b in result["boxes"]], hide_index=True)
            buffer = io.StringIO()
            row = dict(status=status, **result["counts"], complete_view=visible, device=result["device"],
                       seconds=round(result["seconds"],4), action=" ".join(result["actions"]))
            writer = csv.DictWriter(buffer, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
            st.download_button("Save inspection CSV", buffer.getvalue(), "inspection.csv", "text/csv")
    else:
        st.write("Check the preview, confirm visibility, then select **Check this setting**.")
with preview:
    st.subheader("Inspection photo")
    show_boxes = st.toggle("Show detection labels", value=True)
    if show_boxes:
        draw = ImageDraw.Draw(photo)
        label_size = max(13, round(min(photo.size) / 42))
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", label_size)
        except OSError:
            font = ImageFont.load_default()
        for box in result["boxes"]:
            counted = box.confidence >= ACCEPTED
            draw.rectangle(box.box, outline="green" if counted else "orange", width=4)
            draw.text(box.box[:2], f"{box.label} {box.confidence:.0%}", fill="white", font=font,
                      stroke_width=2, stroke_fill="black")
    st.image(photo, caption="Green = counted · Orange = uncertain" if show_boxes else "Original photo")
