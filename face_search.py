"""
Core engine: find a given person (from a reference photo) inside a video.

Pipeline
--------
1. Face DETECTION   : YuNet CNN detector (cv2.FaceDetectorYN)
                      -> bounding box + 5 landmarks (eyes, nose, mouth corners)
2. Face ALIGNMENT   : warp the face so the eyes/nose/mouth land on fixed points
                      (cv2.FaceRecognizerSF.alignCrop)
3. Face EMBEDDING   : SFace CNN maps the aligned 112x112 face to a 128-D vector
4. Face MATCHING    : cosine similarity between reference vector and every face
                      found in the video. similarity >= threshold -> same person
5. Temporal grouping: consecutive matching frames are merged into time segments
                      ("person visible from 00:12 to 00:31")

Can also be used from the command line:
    python face_search.py --ref person.jpg --video clip.mp4 --out result.mp4
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DET_MODEL = os.path.join(BASE_DIR, "models", "face_detection_yunet_2023mar.onnx")
REC_MODEL = os.path.join(BASE_DIR, "models", "face_recognition_sface_2021dec.onnx")

# Recommended cosine threshold for SFace (from the OpenCV model zoo)
DEFAULT_THRESHOLD = 0.363


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #
@dataclass
class Match:
    frame_idx: int
    time_sec: float
    score: float               # cosine similarity
    box: tuple                 # (x, y, w, h) in ORIGINAL frame coordinates
    feat: Optional[np.ndarray] = None   # SFace embedding of the face in the video


@dataclass
class Segment:
    start_sec: float
    end_sec: float
    best_score: float
    best_frame_idx: int
    best_box: tuple
    num_hits: int
    thumbnail: Optional[np.ndarray] = None   # BGR crop of the best-matching face
    frame_snapshot: Optional[np.ndarray] = None  # BGR full frame (annotated)
    feats: List[np.ndarray] = field(default_factory=list)  # video-face embeddings

    @property
    def duration(self) -> float:
        return self.end_sec - self.start_sec


@dataclass
class SearchResult:
    fps: float
    total_frames: int
    duration_sec: float
    frames_processed: int
    faces_seen: int
    matches: List[Match] = field(default_factory=list)
    segments: List[Segment] = field(default_factory=list)
    output_video: Optional[str] = None


def fmt_time(sec: float) -> str:
    m, s = divmod(max(sec, 0.0), 60)
    return f"{int(m):02d}:{s:05.2f}"


# --------------------------------------------------------------------------- #
# Face searcher
# --------------------------------------------------------------------------- #
class FaceSearcher:
    def __init__(self, det_model: str = DET_MODEL, rec_model: str = REC_MODEL,
                 det_score: float = 0.8):
        for p in (det_model, rec_model):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"Model not found: {p}\nRun:  python download_models.py")
        self.detector = cv2.FaceDetectorYN.create(
            det_model, "", (320, 320), det_score, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(rec_model, "")

    # ---- low level -------------------------------------------------------- #
    def set_det_score(self, score: float):
        self.detector.setScoreThreshold(float(score))

    def detect(self, img: np.ndarray) -> np.ndarray:
        """Returns Nx15 array: x,y,w,h, 5 landmarks (x,y), confidence."""
        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img)
        return faces if faces is not None else np.empty((0, 15), np.float32)

    def embed(self, img: np.ndarray, face: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(img, face)
        feat = self.recognizer.feature(aligned)
        return feat.copy()

    def similarity(self, f1: np.ndarray, f2: np.ndarray) -> float:
        return float(self.recognizer.match(f1, f2, cv2.FaceRecognizerSF_FR_COSINE))

    def match_score(self, query_feats: List[np.ndarray], target: np.ndarray, k: int = 3) -> float:
        """Compare one target face (e.g. the face on a document) with many query
        faces (e.g. the person's faces collected from the video).
        Score = mean of the top-k similarities - more robust than a single frame
        (blur, pose) and than the plain average (bad frames)."""
        if not query_feats:
            return -1.0
        sims = sorted((self.similarity(q, target) for q in query_feats), reverse=True)
        top = sims[:k]
        return float(sum(top) / len(top))

    # ---- reference image -------------------------------------------------- #
    def reference_from_image(self, img: np.ndarray):
        """Detect the largest face in the reference photo and return
        (embedding, face_row, annotated_image). Raises ValueError if no face."""
        img = _limit_size(img, 1280)
        faces = self.detect(img)
        if len(faces) == 0:
            # retry with a more permissive detector score
            old = self.detector.getScoreThreshold()
            self.detector.setScoreThreshold(0.5)
            faces = self.detect(img)
            self.detector.setScoreThreshold(old)
        if len(faces) == 0:
            raise ValueError("No face found in the reference image.")
        face = max(faces, key=lambda f: f[2] * f[3])   # largest face
        feat = self.embed(img, face)
        vis = img.copy()
        x, y, w, h = face[:4].astype(int)
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        for i in range(5):
            cv2.circle(vis, (int(face[4 + 2 * i]), int(face[5 + 2 * i])), 2, (0, 0, 255), -1)
        return feat, face, vis

    # ---- video search ----------------------------------------------------- #
    def search_video(
        self,
        video_path: str,
        ref_feats: List[np.ndarray],
        threshold: float = DEFAULT_THRESHOLD,
        frame_step: int = 5,
        proc_width: int = 640,
        max_gap_sec: float = 1.5,
        output_path: Optional[str] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        label: str = "TARGET",
    ) -> SearchResult:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = min(1.0, proc_width / float(W)) if W > 0 else 1.0

        writer, out_file = (None, None)
        if output_path:
            writer, out_file = _open_writer(output_path, fps, (W, H))

        result = SearchResult(fps=fps, total_frames=total,
                              duration_sec=total / fps if total else 0.0,
                              frames_processed=0, faces_seen=0)
        best_crops = {}          # frame_idx -> (crop, annotated frame)
        last_draw = []           # detections reused on skipped frames
        idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps

            if idx % frame_step == 0:
                small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
                faces = self.detect(small)
                result.frames_processed += 1
                result.faces_seen += len(faces)
                last_draw = []
                for f in faces:
                    feat = self.embed(small, f)
                    score = max(self.similarity(feat, r) for r in ref_feats)
                    box = tuple(int(v / scale) for v in f[:4])
                    is_match = score >= threshold
                    last_draw.append((box, score, is_match))
                    if is_match:
                        result.matches.append(Match(idx, t, score, box, feat))
                annotated = _draw(frame.copy(), last_draw, t, label)
                # keep crops for frames that matched (used for thumbnails)
                for box, score, m in last_draw:
                    if m:
                        best_crops[idx] = (_crop(frame, box), annotated)
                        break
            else:
                annotated = _draw(frame.copy(), last_draw, t, label)

            if writer is not None:
                writer.write(annotated)

            idx += 1
            if progress_cb and idx % 10 == 0:
                frac = idx / total if total else 0.0
                progress_cb(min(frac, 1.0), f"Frame {idx}/{total}  ({fmt_time(t)})"
                            f"  - matches so far: {len(result.matches)}")

        cap.release()
        if writer is not None:
            writer.release()
            result.output_video = out_file
        if not total:
            result.total_frames = idx
            result.duration_sec = idx / fps

        result.segments = _group_segments(result.matches, max_gap_sec,
                                          frame_step / fps, best_crops)
        if progress_cb:
            progress_cb(1.0, "Done")
        return result


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _limit_size(img, max_side):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, None, fx=s, fy=s) if s < 1 else img


def _crop(frame, box, pad=0.25):
    x, y, w, h = box
    H, W = frame.shape[:2]
    px, py = int(w * pad), int(h * pad)
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(W, x + w + px), min(H, y + h + py)
    return frame[y0:y1, x0:x1].copy()


def _draw(frame, dets, t, target_label="TARGET"):
    for (x, y, w, h), score, m in dets:
        color = (0, 220, 0) if m else (0, 0, 255)
        label = f"{target_label} {score:.2f}" if m else f"unknown {score:.2f}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3 if m else 1)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x, y - th - 8), (x + tw + 6, y), color, -1)
        cv2.putText(frame, label, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
    cv2.putText(frame, fmt_time(t), (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 255, 0), 2)
    return frame


def _open_writer(path, fps, size):
    """Try browser-playable codecs first (H.264 mp4, then VP8 webm)."""
    root, _ = os.path.splitext(path)
    for fourcc, ext in (("avc1", ".mp4"), ("VP80", ".webm"), ("mp4v", ".mp4")):
        out = root + ext
        w = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if w.isOpened():
            return w, out
        w.release()
    raise IOError("Could not open any video writer")


def _group_segments(matches, max_gap, step_sec, crops):
    segs: List[Segment] = []
    for m in sorted(matches, key=lambda m: m.time_sec):
        if segs and m.time_sec - segs[-1].end_sec <= max_gap:
            s = segs[-1]
            s.end_sec = m.time_sec
            s.num_hits += 1
            if m.feat is not None:
                s.feats.append(m.feat)
            if m.score > s.best_score:
                s.best_score, s.best_frame_idx, s.best_box = m.score, m.frame_idx, m.box
        else:
            segs.append(Segment(m.time_sec, m.time_sec, m.score, m.frame_idx, m.box, 1,
                                feats=[m.feat] if m.feat is not None else []))
    for s in segs:
        s.end_sec += step_sec      # a hit covers until the next sampled frame
        if s.best_frame_idx in crops:
            s.thumbnail, s.frame_snapshot = crops[s.best_frame_idx]
    return segs


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Find a person in a video by face.")
    ap.add_argument("--ref", required=True, nargs="+", help="reference image(s) of the person")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=None, help="annotated output video path")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--step", type=int, default=5, help="process every Nth frame")
    args = ap.parse_args()

    fs = FaceSearcher()
    feats = []
    for p in args.ref:
        img = cv2.imread(p)
        if img is None:
            raise SystemExit(f"Cannot read {p}")
        feats.append(fs.reference_from_image(img)[0])

    res = fs.search_video(args.video, feats, args.threshold, args.step,
                          output_path=args.out,
                          progress_cb=lambda f, m: print(f"\r{f*100:5.1f}%  {m}", end=""))
    print()
    print(f"Video length {fmt_time(res.duration_sec)}, processed {res.frames_processed} frames, "
          f"{res.faces_seen} faces seen, {len(res.matches)} matches")
    if not res.segments:
        print("Person NOT found in the video.")
    for i, s in enumerate(res.segments, 1):
        print(f"  #{i}: {fmt_time(s.start_sec)} -> {fmt_time(s.end_sec)}  "
              f"best similarity {s.best_score:.3f} (frame {s.best_frame_idx})")
    if res.output_video:
        print("Annotated video:", res.output_video)


if __name__ == "__main__":
    main()
