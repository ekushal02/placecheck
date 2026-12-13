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

from backend.tableware import ITEMS, tableware
from backend.rules import ACCEPTED, TARGETS
from backend.station import hardware_name
from backend.monitor import Monitor
from frontend.monitor_ui import render
from frontend.models import select_model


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
def load_model(weights):
    return YOLO(weights)


def summarize(boxes, choices, targets, visible, supported, cutoff):
    counts = dict.fromkeys(ITEMS, 0)
    pending = dict.fromkeys(ITEMS, 0)
    for box, choice in zip(boxes, choices):
        if choice == "Ignore":
            continue
        if choice in ITEMS:
            counts[choice] += 1
        elif box.confidence >= cutoff:
            counts[box.label] += 1
        else:
            pending[box.label] += 1
    review, actions = [], []
    if not visible:
        review.append("Confirm the full setting is visible or retake the photo.")
    if not any(counts[k] for k in targets):
        review.append("No required items confirmed. Check the image and the labels.")
    for name, goal in targets.items():
        diff = goal - counts[name]
        if name not in supported:
            review.append(f"{name.title()} detection is unavailable with these settings.")
        elif pending[name]:
            review.append(f"Verify {name} in the photo before adjusting the setting.")
        elif diff:
            actions.append(f"{name.title()} · Check for {abs(diff)} {'missing' if diff > 0 else 'extra'}.")
    if review:
        return "Review", review, counts, pending
    if actions:
        return "Adjust", actions, counts, pending
    return "Ready", ["The setting matches your checklist."], counts, pending


st.set_page_config(page_title="PlaceCheck | Inspection desk", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root{--ink:#182432;--secondary:#47586b;--line:#d7dfe7;--blue:#235dba}
.stApp,[data-testid="stMain"]{background:#f5f7fa;color:var(--ink)}
.stApp,.stApp p,.stApp label,.stApp button,.stApp input,.stApp h1,.stApp h2,.stApp h3,.pc-brand,.pc-item{font-family: "Source Sans Pro","Source Sans 3",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
.block-container{max-width:1230px;padding:3.4rem clamp(1.2rem,3.5vw,3.5rem) 3rem}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{
  --ink:#143d32;
  background:radial-gradient(ellipse at 0% 0%,#eff6dc 0%,transparent 48%),
             linear-gradient(155deg,#d8efdf 0%,#c6e5d5 58%,#a2cbb9 100%);
  color:var(--ink);border-right:1px solid #a6c8b9;
}
[data-testid="stSidebar"] .pc-mark{background:linear-gradient(145deg,#238566,#0c5444);box-shadow:0 3px 8px #14473524}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#3c6256}
[data-testid="stSidebar"] [data-baseweb="select"]>div{background:#f7fcf9;color:#143d32;border-color:#9cbfae;border-radius:10px}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#ffffff60}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked)>div:first-child{background:#10664d!important;border-color:#10664d!important}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p{color:#104d3c;font-weight:600}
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
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#f4fcf7;box-shadow:inset 0 0 0 1px #8ebda8}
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

detailed = st.sidebar.toggle("Detailed photo scan", key="detailed_photo",
    help="Uses YOLOv8s at 960 pixels for this photo. Live monitoring keeps its own detector.")
size, cutoff = 640, ACCEPTED
if detailed:
    weights, size, cutoff = "yolov8s.pt", 960, 0.50
    st.sidebar.caption("Experimental · slower · verify possible false positives")
else:
    weights = select_model("photo_model")
st.sidebar.caption(f"{Path(weights).stem} · {size} px · count at {cutoff:.0%} or higher")
st.sidebar.caption("Scan all tableware · Choose what is required")
required = st.sidebar.multiselect("Required items", ITEMS, default=list(TARGETS))
with st.sidebar.expander("Expected quantities & plates"):
    targets = {name: st.number_input(name.title(), 1, 99, 1, key="qty_"+name) for name in required}
    plates = st.toggle("Estimate plates from round rims", True)
    st.caption("All supported items are shown. Only required items affect the checklist.")
st.markdown('<h1 class="pc-title">Station inspection</h1>', unsafe_allow_html=True)
sources = ["Upload photo", "Browser camera", "Try an example"]
camera_index = os.getenv("PLACECHECK_CAMERA_INDEX")
if camera_index is not None and not monitor.active():
    sources.append("Station USB camera")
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
key = (source, photo_id, visible, weights, plates, size, cutoff)
if st.session_state.get("inspection", {}).get("key") != key:
    st.session_state.pop("inspection", None)
if not required:
    st.sidebar.info("Choose at least one required item.")
    st.stop()
if st.sidebar.button("Check this setting", type="primary"):
    try:
        with st.spinner("Checking the photo…"):
            model = load_model(weights)
            start = perf_counter()
            boxes = tableware(model, photo, plates, imgsz=size)
            elapsed = perf_counter() - start
            labels = set(model.names.values())
            estimated = plates and "plate" not in labels
            st.session_state.inspection = dict(key=key, boxes=boxes, token=uuid.uuid4().hex,
                supported=labels | ({"plate"} if estimated else set()), estimated=estimated,
                seconds=elapsed, device=str(getattr(model.predictor, "device", "unknown")))
    except Exception as exc:
        st.session_state.pop("inspection", None)
        st.error(f"Inspection failed. Check the model installation and retry. {exc}")
result = st.session_state.get("inspection")
if not result:
    preview_slot.image(photo, caption="Check that the full setting fits in the frame.", width=460)
    st.stop()
summary_slot = st.empty()
def score(box):
    return "rim estimate" if box.label == "plate" and result["estimated"] else f"{box.confidence:.0%}"


choices = []
if result["boxes"]:
    with st.expander("Verify or correct labels"):
        st.caption("Choose an item to confirm it manually, or Ignore to discard a box. Original predictions stay in Inspection details.")
        for i, box in enumerate(result["boxes"], 1):
            choices.append(st.selectbox(f"#{i} · {box.label} · {score(box)}", ["Model", *ITEMS, "Ignore"],
                                        key=f"{result['token']}-{i}"))
status, actions, counts, pending = summarize(result["boxes"], choices, targets, visible, result["supported"], cutoff)
if any(c != "Model" for c in choices):
    actions.append("Includes manual edits. See Inspection details for original predictions.")
headline = actions[0]
rest = "".join(f"<p>{escape(action)}</p>" for action in actions[1:])
summary_slot.markdown(f'<section class="pc-result {status.lower()}"><span class="pc-state">{status}</span>'
            f'<h2>{escape(headline)}</h2>{rest}</section>', unsafe_allow_html=True)
cards = []
for name, goal in targets.items():
    count = counts[name]
    detail = ("Unavailable" if name not in result["supported"] else
              f"Verify {pending[name]} uncertain" if pending[name] else
              "On target" if count == goal else
              f"{goal-count} short" if count < goal else f"{count-goal} extra")
    cards.append(f'<div class="pc-item"><strong>{name.title()}</strong><b>{count} <em>/ {goal}</em></b>'
                 f'<small>{detail}</small></div>')
preview, panel = st.columns([1.6, 1], gap="medium")
with panel:
    if result:
        st.subheader("Item checklist")
        st.markdown('<div class="pc-list">' + "".join(cards) + "</div>", unsafe_allow_html=True)
        matched = sum(counts[k] == v and not pending[k] for k,v in targets.items())
        st.caption(f"{matched} of {len(targets)} required item types match.")
        extras = []
        for k in ITEMS:
            if k in targets:
                continue
            value = str(counts[k]) if k in result["supported"] else "Off"
            if pending[k]:
                value += f" · {pending[k]} uncertain"
            extras.append(f'<div class="pc-item"><strong>{k.title()}</strong><b>{value}</b></div>')
        if extras:
            st.subheader("Other tableware")
            st.markdown('<div class="pc-list">' + "".join(extras) + "</div>", unsafe_allow_html=True)
            st.caption("Optional items do not need to match a target.")
        if result["estimated"]:
            st.caption("Plate counts are round-rim estimates. Check for bowls or other circles.")
        for left, right in conflicting_labels(result["boxes"]):
            st.warning(f"The {left} and {right} labels overlap in the photo. Check whether both boxes point to the same object before moving an item.")
        with st.expander("Inspection details"):
            st.table([{"Item": k.title(), "Expected": str(targets.get(k, "—")), "Counted": v, "Uncertain": pending[k]} for k,v in counts.items()])
            st.write(f"Model: {Path(weights).name} · {size} px · count threshold: {cutoff:.0%}")
            st.write(f"Computer: {hardware_name()}")
            st.write(f"Inference device: {result['device']} · Detection time: {result['seconds']:.3f} s")
            if result["boxes"]:
                st.dataframe([{"Box": i, "Original": b.label, "Confidence": score(b),
                               "Decision": c if c != "Model" else ("Count" if b.confidence >= cutoff else "Uncertain")}
                              for i,(b,c) in enumerate(zip(result["boxes"],choices),1)], hide_index=True)
            buffer = io.StringIO()
            row = dict(model=Path(weights).name, pixels=size, cutoff=cutoff, status=status, **counts, targets=str(targets), uncertain=str(pending),
                       edits=str([(i,b.label,c) for i,(b,c) in enumerate(zip(result["boxes"],choices),1) if c!="Model"]),
                       plate_estimate=result["estimated"], complete_view=visible, device=result["device"],
                       seconds=round(result["seconds"],4), action=" ".join(actions))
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
        for i,(box, choice) in enumerate(zip(result["boxes"], choices),1):
            manual = choice != "Model"
            color = "#235dba" if manual else ("green" if box.confidence >= cutoff else "orange")
            text = choice if manual else f"{box.label} {score(box)}"
            draw.rectangle(box.box, outline=color, width=4)
            draw.text(box.box[:2], f"#{i} {text}", fill="white", font=font,
                      stroke_width=2, stroke_fill="black")
    st.image(photo, caption="Green = counted · Orange = uncertain · Blue = manual" if show_boxes else "Original photo")
