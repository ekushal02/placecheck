import random
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from backend.detector import detect
from backend.rules import assess

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "data/coco/candidates"
OUT = ROOT / "evaluation"
MANIFEST = OUT / "coco_review.csv"
RESULTS = OUT / "coco_results.csv"
SUMMARY = OUT / "coco_summary.md"
PATTERN = re.compile(r"cup(\d+)_fork(\d+)_spoon(\d+)_(\d+)\.jpg$")
TARGETS = ["cup", "fork", "spoon"]


def select_images():
    rng = random.Random(42)
    groups = defaultdict(list)
    for path in sorted(CANDIDATES.glob("*.jpg")):
        match = PATTERN.fullmatch(path.name)
        if not match:
            continue
        counts = tuple(map(int, match.groups()[:3]))
        if counts == (1, 1, 1):
            group = "complete"
        elif max(counts) > 1:
            group = "extra_or_mixed"
        else:
            group = "missing"
        groups[group].append((path.name, counts))

    for group in groups.values():
        rng.shuffle(group)

    rows = []
    for split, quotas in [
        ("dev", {"complete": 2, "extra_or_mixed": 3, "missing": 5}),
        ("test", {"complete": 5, "extra_or_mixed": 10, "missing": 15}),
    ]:
        for group, quota in quotas.items():
            for _ in range(quota):
                pool = groups[group]
                if not pool:
                    pool = max(groups.values(), key=len)
                if not pool:
                    raise ValueError("Fewer than 40 candidates are available.")
                filename, counts = pool.pop()
                rows.append(dict(filename=filename, split=split,
                                 cup=counts[0], fork=counts[1], spoon=counts[2],
                                 view="Clear", use=True))
    return pd.DataFrame(rows)


def save_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


@st.cache_resource
def load_model():
    return YOLO(str(ROOT / "yolov8n.pt"))


st.set_page_config(page_title="PlaceCheck evaluation", layout="wide")
st.title("PlaceCheck batch evaluation")
if not CANDIDATES.is_dir():
    st.error("Missing data/coco/candidates. Run from the project with the downloaded images.")
    st.stop()

if not MANIFEST.exists():
    save_csv(select_images(), MANIFEST)
frame = pd.read_csv(MANIFEST)

st.write("Inspect the numbered thumbnails. Correct the counts in the table below. "
         "Choose Unclear for a cropped or obscured setting. Uncheck use for unrelated "
         "scenes or tables with several settings. Save before running evaluation.")

columns = st.columns(5)
for i, row in frame.iterrows():
    with Image.open(CANDIDATES / row.filename) as source:
        thumb = source.convert("RGB")
        thumb.thumbnail((250, 180))
    columns[i % 5].image(thumb, caption=f"{i} · {row.split} · "
                                        f"{row.cup}/{row.fork}/{row.spoon}")

edited = st.data_editor(
    frame, disabled=["filename", "split"],
    column_config={
        "view": st.column_config.SelectboxColumn(options=["Clear", "Unclear"], required=True),
        **{key: st.column_config.NumberColumn(min_value=0, step=1, required=True)
           for key in TARGETS},
    },
    key="labels",
)
if st.button("Save reviewed labels"):
    save_csv(edited, MANIFEST)
    st.success("Labels saved.")

if st.button("Run saved labels and build report"):
    if not edited.equals(pd.read_csv(MANIFEST)):
        st.error("Save your edited labels first.")
        st.stop()
    selected = edited[edited["use"]]
    if selected.empty:
        st.error("Select at least one usable image.")
        st.stop()

    model = load_model()
    with Image.open(CANDIDATES / selected.iloc[0].filename) as first:
        detect(model, first.convert("RGB"))  # warm up before measuring

    records = []
    progress = st.progress(0)
    for index, row in enumerate(selected.itertuples(index=False), start=1):
        clear = row.view == "Clear"
        actual = (row.cup, row.fork, row.spoon)
        expected = "Review" if not clear else (
            "Ready" if actual == (1, 1, 1) else "Adjust"
        )
        with Image.open(CANDIDATES / row.filename) as source:
            photo = source.convert("RGB")
        start = time.perf_counter()
        boxes = detect(model, photo)
        seconds = time.perf_counter() - start
        status, _, counts = assess(boxes, clear)
        predicted = tuple(counts[key] for key in TARGETS)
        records.append(dict(
            filename=row.filename, split=row.split, clear=clear,
            cup=row.cup, fork=row.fork, spoon=row.spoon,
            pred_cup=predicted[0], pred_fork=predicted[1], pred_spoon=predicted[2],
            expected=expected, predicted=status, exact_counts=actual == predicted,
            decision_correct=expected == status, inference_seconds=seconds,
        ))
        progress.progress(index / len(selected))

    results = pd.DataFrame(records)
    save_csv(results, RESULTS)
    lines = ["# PlaceCheck evaluation", "",
             "Source: selected COCO 2017 validation images. Counts were initialized "
             "from COCO annotations. The reviewer supplied visibility to the app. "
             "The detector uses COCO-pretrained weights.", ""]
    for split in ["dev", "test"]:
        part = results[results.split == split]
        if part.empty:
            continue
        clear = part[part.clear]
        deficient = part[part.expected == "Adjust"]
        lines.extend([
            f"## {split.capitalize()} results", "",
            f"- Included images: {len(part)}",
            f"- Correct decisions: {int(part.decision_correct.sum())}/{len(part)}",
            f"- Exact counts on clear images: {int(clear.exact_counts.sum())}/{len(clear)}"
            if len(clear) else "- Exact counts: no clear images",
            f"- Deficient settings marked Ready: "
            f"{int((deficient.predicted == 'Ready').sum())} of {len(deficient)}",
            f"- Median warm inference: {statistics.median(part.inference_seconds):.3f} s",
            "",
        ])
    SUMMARY.write_text("\n".join(lines), encoding="utf-8")
    st.markdown(SUMMARY.read_text())
    st.write("Images with incorrect decisions")
    st.dataframe(results[~results.decision_correct])
