"""
Illegal Parking Detection — Streamlit MVP
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(
    page_title="Illegal Parking Detector",
    layout="wide",
)

# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_sample_frame(video_path: str) -> np.ndarray | None:
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def bgr_to_pil(frame: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def parse_canvas_objects(canvas_data, display_w, display_h, orig_w, orig_h, labels):
    objects = (canvas_data or {}).get("objects", []) or []
    polygons = []
    for i, obj in enumerate(objects):
        obj_type = obj.get("type")
        if obj_type == "rect":
            left = obj.get("left", 0)
            top = obj.get("top", 0)
            w = obj.get("width", 10) * obj.get("scaleX", 1)
            h = obj.get("height", 10) * obj.get("scaleY", 1)
            pts_disp = [(left, top), (left+w, top), (left+w, top+h), (left, top+h)]
        elif obj_type in ("path", "polygon"):
            path = obj.get("path", [])
            pts_disp = []
            for cmd in path:
                if cmd[0] in ("M", "L") and len(cmd) >= 3:
                    pts_disp.append((cmd[1], cmd[2]))
                elif cmd[0] == "Q" and len(cmd) >= 5:
                    pts_disp.append((cmd[3], cmd[4]))
        else:
            continue
        if len(pts_disp) < 3:
            continue
        sx = orig_w / display_w
        sy = orig_h / display_h
        pts_orig = [(x * sx, y * sy) for x, y in pts_disp]
        label = labels[i] if i < len(labels) else "no_parking_zone"
        polygons.append({"points": pts_orig, "label": label})
    return polygons


def build_checker(polygons):
    from zone_checker import PixelZoneChecker
    checker = PixelZoneChecker()
    for p in polygons:
        checker.add_zone(p["label"], p["points"])
    return checker


# ── Session state ─────────────────────────────────────────────────────────────
for _k, _v in {
    "uploaded_name": None,
    "video_path": None,
    "sample_frame": None,
    "canvas_w": 700,
    "canvas_h": 400,
    "violations": [],
    "raw_violation_count": 0,
    "annotated_frames": [],
    "run_complete": False,
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    no_parking_dwell = st.slider(
        "No-Parking dwell (seconds)", min_value=1, max_value=30, value=5, step=1,
    )
    st.caption("How long a vehicle must sit in a no-parking zone before flagging.")
    st.divider()
    st.caption("Footpath dwell: 3 s  |  Crossing overlap: 15%  |  Crossing frames: 2")
    st.divider()
    tracker_backend = "sort"
    reid_threshold = 0.3
    st.divider()
    velocity_threshold = st.slider(
        "Motion filter (px/frame, 0 = off)",
        min_value=0, max_value=30, value=5, step=1,
        help="Moving vehicles above this speed pause their dwell timer instead of accumulating time.",
    )
    st.divider()
    det_conf = st.slider(
        "Detection confidence",
        min_value=0.15, max_value=0.60, value=0.35, step=0.05,
        help="Lower to catch partially visible corner/edge vehicles; higher to reduce false positives.",
    )

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("Illegal Parking Detection")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — Upload
# ═════════════════════════════════════════════════════════════════════════════
st.header("Step 1 — Upload Video")
uploaded = st.file_uploader("Choose a .mp4 or .mov file", type=["mp4", "mov"])

if uploaded is not None:
    # Key off filename so temp-file re-creation on reruns doesn't wipe results
    if st.session_state["uploaded_name"] != uploaded.name:
        suffix = Path(uploaded.name).suffix
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(uploaded.read())
        tmp.close()
        frame = extract_sample_frame(tmp.name)
        st.session_state["uploaded_name"] = uploaded.name
        st.session_state["video_path"] = tmp.name
        st.session_state["sample_frame"] = frame
        st.session_state["run_complete"] = False
        st.session_state["violations"] = []
        st.session_state["annotated_frames"] = []
        if frame is not None:
            orig_h, orig_w = frame.shape[:2]
            cw = 700
            st.session_state["canvas_w"] = cw
            st.session_state["canvas_h"] = int(cw * orig_h / orig_w)

    if st.session_state["sample_frame"] is not None:
        st.success(f"Loaded: **{uploaded.name}**")
        orig_h, orig_w = st.session_state["sample_frame"].shape[:2]
        st.caption(f"Resolution: {orig_w}×{orig_h}")
    else:
        st.error("Could not read a frame from the video.")
else:
    st.info("Upload a video clip to get started.")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — Draw Zones  (only shown after upload)
# ═════════════════════════════════════════════════════════════════════════════
if st.session_state["sample_frame"] is not None:
    st.divider()
    st.header("Step 2 — Draw Violation Zones")
    st.markdown(
        "Select the **polygon** drawing tool in the toolbar, then click to place "
        "vertices and **double-click** to close each polygon. "
        "Assign a zone type below each polygon after drawing."
    )

    frame = st.session_state["sample_frame"]
    orig_h, orig_w = frame.shape[:2]
    CANVAS_W = st.session_state["canvas_w"]
    CANVAS_H = st.session_state["canvas_h"]
    bg_image = bgr_to_pil(frame).resize((CANVAS_W, CANVAS_H))

    canvas_result = st_canvas(
        fill_color="rgba(255, 165, 0, 0.25)",
        stroke_width=2,
        stroke_color="#FF4500",
        background_color="#000000",
        background_image=bg_image,
        update_streamlit=True,
        height=CANVAS_H,
        width=CANVAS_W,
        drawing_mode="polygon",
        display_toolbar=True,
        key="main_canvas",
    )

    # Zone labels
    n_objects = 0
    labels: list[str] = []

    raw = canvas_result if not isinstance(canvas_result, type) else None
    if raw is not None and raw.json_data:
        objs = raw.json_data.get("objects") or []
        n_objects = len(objs)

    if n_objects > 0:
        st.markdown(f"**Label your {n_objects} zone(s):**")
        label_cols = st.columns(min(n_objects, 4))
        for i in range(n_objects):
            label_cols[i % len(label_cols)].selectbox(
                f"Zone {i+1}", ["Illegal Parking"], key=f"zlabel_{i}"
            )
            labels.append("footpath")  # backend zone label unchanged
    else:
        st.caption("No zones drawn yet.")

    st.divider()
    can_run = st.session_state["video_path"] is not None and n_objects > 0

    if not can_run:
        st.warning("Draw at least one zone polygon before running.")

    if st.button("Run Pipeline", type="primary", disabled=not can_run):
        json_data = raw.json_data if raw is not None else None
        polygons = parse_canvas_objects(json_data, CANVAS_W, CANVAS_H, orig_w, orig_h, labels)
        if not polygons:
            st.error("Could not parse any polygons from the canvas.")
        else:
            checker = build_checker(polygons)
            bar = st.progress(0.0, text="Processing…")

            from pipeline import run_pipeline
            with st.spinner("Running detection pipeline…"):
                raw_violations, violations, annotated_frames = run_pipeline(
                    st.session_state["video_path"],
                    checker,
                    no_parking_dwell_sec=float(no_parking_dwell),
                    velocity_threshold=float(velocity_threshold),
                    progress_callback=lambda f: bar.progress(min(f, 1.0)),
                    tracker_backend=tracker_backend,
                    reid_threshold=reid_threshold,
                    det_conf=float(det_conf),
                )

            bar.progress(1.0, text="Done!")
            st.session_state["violations"] = violations
            st.session_state["raw_violation_count"] = len(raw_violations)
            st.session_state["annotated_frames"] = annotated_frames
            st.session_state["run_complete"] = True
            _shown = sum(1 for v in violations if v.get("duplicate_count", 1) > 1)
            st.success(f"Done — {_shown} unique violation(s) found. Scroll down for results.")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — Results  (only shown after run)
# ═════════════════════════════════════════════════════════════════════════════
if st.session_state["run_complete"]:
    violations = [
        v for v in st.session_state["violations"]
        if v.get("duplicate_count", 1) > 1
    ]
    raw_count = st.session_state.get("raw_violation_count", len(violations))
    annotated_frames = st.session_state["annotated_frames"]

    st.divider()
    st.header("Step 3 — Results")

    # Summary metrics
    col_a, col_b = st.columns(2)
    col_a.metric("Unique Violations", len(violations))
    col_b.metric("Illegal Parking",   sum(1 for v in violations if v["violation_type"] == "footpath_parking"))
    st.caption(f"Unique vehicles flagged: **{len({v['track_id'] for v in violations})}**")

    # Dedup stat line
    if raw_count > len(violations):
        st.info(
            f"Detected **{raw_count}** raw flags, consolidated into "
            f"**{len(violations)}** unique violation(s) after removing duplicates "
            f"caused by track-ID re-assignment."
        )

    st.divider()

    # Violations table
    st.subheader("Flagged Violations")
    if not violations:
        st.success("No violations detected.")
    else:
        df = pd.DataFrame(violations)
        # Ensure dedup columns exist even for older session data
        if "duplicate_count" not in df.columns:
            df["duplicate_count"] = 1
        if "merged_track_ids" not in df.columns:
            df["merged_track_ids"] = df["track_id"].apply(lambda x: [x])

        # Human-readable "seen N times" label for the table
        df["seen"] = df["duplicate_count"].apply(
            lambda n: f"seen {(n or 1)}x"
        )

        vtype_filter = st.multiselect(
            "Filter by type",
            options=["Illegal Parking"],
            default=["Illegal Parking"],
        )
        _display_to_type = {"Illegal Parking": "footpath_parking"}
        _selected_types = [_display_to_type[d] for d in vtype_filter if d in _display_to_type]
        df_f = df[df["violation_type"].isin(_selected_types)] if _selected_types else df
        display_df = df_f.copy()
        display_df["violation_type"] = display_df["violation_type"].replace({"footpath_parking": "Illegal Parking"})
        st.dataframe(
            display_df[["track_id", "violation_type", "timestamp_sec", "frame_index", "seen"]],
            use_container_width=True,
        )

        # Crop thumbnails
        if len(df_f) > 0:
            st.subheader("Crop Thumbnails")
            n_cols = min(4, len(df_f))
            tcols = st.columns(n_cols)
            for i, (_, row) in enumerate(df_f.iterrows()):
                cp = row.get("crop_path", "")
                dup = int(row.get("duplicate_count", 1))
                badge = f" ✕{dup}" if dup > 1 else ""
                if cp and os.path.exists(cp):
                    _vtype_label = "Illegal Parking" if row["violation_type"] == "footpath_parking" else row["violation_type"]
                    tcols[i % n_cols].image(
                        Image.open(cp),
                        caption=f"ID:{row['track_id']} {_vtype_label}{badge}",
                        use_container_width=True,
                    )
                else:
                    tcols[i % n_cols].caption(f"ID:{row['track_id']} — crop missing")

    st.divider()

    # Annotated frame viewer
    st.subheader("Annotated Frame Viewer")
    if annotated_frames:
        frame_no = st.slider("Frame", 0, len(annotated_frames) - 1, 0, key="frame_slider")
        st.image(bgr_to_pil(annotated_frames[frame_no]), caption=f"Frame {frame_no}", use_container_width=True)

        if st.button("Export annotated video to output/annotated.mp4"):
            h, w = annotated_frames[0].shape[:2]
            writer = cv2.VideoWriter("output/annotated.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
            prog = st.progress(0.0, text="Writing…")
            for fi, af in enumerate(annotated_frames):
                writer.write(af)
                prog.progress((fi + 1) / len(annotated_frames))
            writer.release()
            st.success("Saved to `output/annotated.mp4`")
