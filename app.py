"""
Streamlit UI

  Step 1  photo of the person
  Step 2  video  -> find WHEN / WHERE the person appears
  Step 3  identity documents (passport / ID card)
          -> compare the person's face FROM THE VIDEO with the face on each document
          -> tell which document (identity) the person is

Run:   python -m streamlit run app.py
"""
import glob
import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from face_search import DEFAULT_THRESHOLD, FaceSearcher, fmt_time

st.set_page_config(page_title="Find & Identify Person", page_icon="🎯", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOC_DIR = os.path.join(BASE_DIR, "documents")
IMG_EXT = ("jpg", "jpeg", "png", "bmp", "webp")


@st.cache_resource
def load_searcher():
    return FaceSearcher()


@st.cache_data(show_spinner="Reading document (face + OCR + MRZ)...")
def analyse_document(data: bytes):
    from document_id import read_document
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else read_document(img, load_searcher())


def to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


TMP = os.path.join(tempfile.gettempdir(), "face_search_app")
os.makedirs(TMP, exist_ok=True)

# --------------------------------------------------------------------------- #
st.title("🎯 Face Detection & Person Identification")
st.caption("① photo of a person → ② find the person in a video → "
           "③ match the person's face from the video with identity documents.  "
           "Detector: YuNet · Recognizer: SFace · OCR: RapidOCR + MRZ")

try:
    searcher = load_searcher()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider("Video match threshold", 0.20, 0.70, DEFAULT_THRESHOLD, 0.01,
                          help="Cosine similarity needed to say a face in the video is the "
                               "person in the photo. 0.363 = recommended for SFace.")
    doc_threshold = st.slider("Document match threshold", 0.20, 0.70, 0.33, 0.01,
                              help="Document photos are printed and scanned, so a slightly "
                                   "lower threshold than for video usually works better.")
    frame_step = st.slider("Process every N-th frame", 1, 30, 5)
    proc_width = st.select_slider("Processing width (px)", [320, 480, 640, 960, 1280], 640,
                                  help="Increase if faces are small/far away.")
    det_score = st.slider("Face detector confidence", 0.3, 0.95, 0.8, 0.05)
    max_gap = st.slider("Merge appearances closer than (sec)", 0.0, 5.0, 1.5, 0.5)
    make_video = st.checkbox("Create annotated output video", True)

# ===================== STEP 1 + 2 : photo + video ========================== #
c1, c2 = st.columns(2)
ref_feats, ref_faces = [], []      # embeddings + face crops of the reference photo(s)
with c1:
    st.subheader("1️⃣ Photo of the person")
    ref_files = st.file_uploader("One or more photos of the same person", type=IMG_EXT,
                                 accept_multiple_files=True)
    if ref_files:
        cols = st.columns(min(len(ref_files), 4))
        for i, f in enumerate(ref_files):
            img = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            with cols[i % len(cols)]:
                if img is None:
                    st.error(f"Cannot read {f.name}")
                    continue
                try:
                    feat, face, vis = searcher.reference_from_image(img)
                    ref_feats.append(feat)
                    x, y, w, h = face[:4].astype(int)
                    p = int(0.3 * h)
                    ref_faces.append(vis[max(0, y - p):y + h + p, max(0, x - p):x + w + p].copy())
                    st.image(to_rgb(vis), caption=f"{f.name} ({face[-1]:.2f})", width=200)
                except ValueError as e:
                    st.image(to_rgb(img), caption=f.name, width=200)
                    st.warning(f"{f.name}: {e}")

with c2:
    st.subheader("2️⃣ Video")
    vid_file = st.file_uploader("Video to search", type=["mp4", "avi", "mov", "mkv", "webm"])
    video_path = None
    if vid_file:
        video_path = os.path.join(TMP, "input_" + vid_file.name)
        if not os.path.exists(video_path) or os.path.getsize(video_path) != vid_file.size:
            with open(video_path, "wb") as fh:
                fh.write(vid_file.getbuffer())
        st.video(video_path)

if st.button("🔍 Search person in video", type="primary",
             disabled=not (ref_feats and video_path)):
    searcher.set_det_score(det_score)
    bar = st.progress(0.0, "Starting...")
    out_path = os.path.join(TMP, "annotated_output.mp4") if make_video else None
    try:
        res = searcher.search_video(
            video_path, ref_feats, threshold=threshold, frame_step=frame_step,
            proc_width=proc_width, max_gap_sec=max_gap, output_path=out_path,
            progress_cb=lambda f, m: bar.progress(f, m))
        st.session_state["result"] = res
        st.session_state["ref_feats"] = ref_feats
    except Exception as e:
        st.error(f"Error: {e}")
    bar.empty()

res = st.session_state.get("result")
if res:

    # ===================== Video results ======================================= #
    st.divider()
    st.header("📊 Video results")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Video length", fmt_time(res.duration_sec))
    m2.metric("Frames analysed", res.frames_processed)
    m3.metric("Faces detected", res.faces_seen)
    m4.metric("Appearances found", len(res.segments))

    if not res.segments:
        st.warning("❌ The person was **not found** in this video. Try lowering the threshold, "
                   "processing every frame, or increasing the processing width.")
    else:
        total_on = sum(s.duration for s in res.segments)
        st.success(f"✅ Person found in **{len(res.segments)}** segment(s), visible for about "
                   f"**{total_on:.1f} s** ({100 * total_on / max(res.duration_sec, 1e-6):.1f}% "
                   f"of the video).")
        df = pd.DataFrame([{"time (s)": m.time_sec, "similarity": m.score} for m in res.matches])
        st.scatter_chart(df.groupby("time (s)", as_index=False).max(),
                         x="time (s)", y="similarity", height=200)
        st.dataframe(pd.DataFrame([{
            "#": i + 1, "start": fmt_time(s.start_sec), "end": fmt_time(s.end_sec),
            "duration (s)": round(s.duration, 2), "best similarity": round(s.best_score, 3),
            "position (x,y,w,h)": str(s.best_box)} for i, s in enumerate(res.segments)]),
            hide_index=True, width="stretch")
        cols = st.columns(4)
        for i, s in enumerate(res.segments):
            with cols[i % 4]:
                if s.frame_snapshot is not None:
                    st.image(to_rgb(s.frame_snapshot), width="stretch")
                st.markdown(f"**#{i + 1}** {fmt_time(s.start_sec)} → {fmt_time(s.end_sec)} · "
                            f"sim **{s.best_score:.3f}**")

    if res.output_video and os.path.exists(res.output_video):
        with st.expander("🎬 Annotated video", expanded=False):
            start = 0
            if res.segments:
                opts = ["From beginning"] + [f"#{i + 1}  {fmt_time(s.start_sec)}"
                                             for i, s in enumerate(res.segments)]
                choice = st.selectbox("Jump to appearance", opts)
                if choice != opts[0]:
                    start = int(res.segments[opts.index(choice) - 1].start_sec)
            st.video(res.output_video, start_time=start)
            with open(res.output_video, "rb") as fh:
                st.download_button("⬇️ Download annotated video", fh,
                                   file_name=os.path.basename(res.output_video))

# ===================== STEP 3 : match photo with documents ================= #
st.divider()
st.header("3️⃣ Match the person's photo with identity documents")

if not ref_feats:
    st.info("Upload a photo of the person in step 1 first.")
    st.stop()
st.caption("The face on each document is compared with the reference photo(s) from step 1. "
           "Only the documents that match are shown.")

folder_docs = sorted(p for p in glob.glob(os.path.join(DOC_DIR, "*"))
                     if p.lower().endswith(IMG_EXT))
sources = [(os.path.basename(p), open(p, "rb").read()) for p in folder_docs]

if not sources:
    st.info("No documents found. Put passport / ID card images in the `documents/` folder.")
    st.stop()
st.caption(f"Checking {len(sources)} document(s) in the `documents/` folder.")

matches, no_face = [], []
for name, data in sources:
    doc = analyse_document(data)
    if doc is None or doc.face_feat is None:
        no_face.append(name)
        continue
    sims = [searcher.similarity(p, doc.face_feat) for p in ref_feats]
    best_i = int(np.argmax(sims))
    if sims[best_i] >= doc_threshold:
        matches.append({"name": name, "doc": doc, "score": sims[best_i], "ref": best_i})
matches.sort(key=lambda m: -m["score"])

if not matches:
    st.error(f"❌ No document matches the person in the photo "
             f"({len(sources)} document(s) checked, threshold {doc_threshold:.2f}).")
else:
    st.success(f"✅ {len(matches)} matching document(s) found "
               f"({len(sources)} checked).")

for m in matches:
    d = m["doc"]
    with st.container(border=True):
        a, b, c = st.columns([1, 1, 2])
        with a:
            if m["ref"] < len(ref_faces):
                st.image(to_rgb(ref_faces[m["ref"]]), caption="Reference photo", width=170)
        with b:
            if d.face_crop is not None:
                st.image(to_rgb(d.face_crop), caption="Face on the document", width=170)
        with c:
            st.subheader(d.full_name or m["name"])
            st.markdown(f"Similarity **{m['score']:.3f}** · `{m['name']}` · {d.doc_format}")
            if d.fields:
                st.dataframe(pd.DataFrame({"Field": list(d.fields),
                                           "Value": list(d.fields.values()),
                                           "Read from": [d.sources.get(k, "") for k in d.fields]}),
                             hide_index=True, width="stretch")
            if d.checks:
                st.caption("MRZ check digits: all valid ✔" if d.mrz_valid else
                           "⚠️ Some MRZ check digits failed - verify the fields.")
            elif d.fields:
                st.caption("MRZ check digits not available (2nd MRZ line not readable).")
        if d.annotated is not None:
            st.image(to_rgb(d.annotated), caption=f"Document: {m['name']}", width="stretch")

if no_face:
    st.caption("No face found on: " + ", ".join(f"`{n}`" for n in no_face))
