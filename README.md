# Face Detection & Person Identification in Video

Give the system a **photo of a person** and a **video**. It finds **when** (timestamps)
and **where** (bounding box) that person appears in the video.

## How it works

```
reference photo ──► YuNet face detector ──► align (5 landmarks) ──► SFace CNN ──► 128-D embedding ─┐
                                                                                                    │ cosine
video frame ──────► YuNet face detector ──► align (5 landmarks) ──► SFace CNN ──► 128-D embedding ─┤ similarity
   (every N-th)        (all faces)                                                                  ▼
                                                                         score ≥ threshold ?  → TARGET (green box)
                                                                                              → unknown (red box)
matching frames ──► merged into time segments ("visible 00:12 → 00:31")
```

| Stage | Method | Notes |
|---|---|---|
| Detection | **YuNet** (`cv2.FaceDetectorYN`), lightweight CNN | outputs box + 5 landmarks + confidence |
| Alignment | similarity transform onto a 112×112 template (`alignCrop`) | normalizes pose/scale |
| Recognition | **SFace** (`cv2.FaceRecognizerSF`), trained with sigmoid-constrained hypersphere loss | 128-D feature |
| Matching | cosine similarity, threshold **0.363** (recommended) | max over all reference photos |
| Temporal | group hits whose gap < *max_gap* seconds | gives appearance segments |

## Step 3: identify the person with documents (passport / ID card)

After the person is found in the video, the app identifies **who** they are by matching
their face **from the video** against the face on identity documents:

```
video segments of the person ──► SFace embeddings of the person (many frames)
                                                │
document image ─┬─► YuNet ─► portrait face ─► SFace embedding
                │                               │
                │            score = mean of top-3 cosine similarities ──► best document ≥ threshold
                │                                                            = identity of the person
                └─► RapidOCR (text detection + recognition)
                        ├─► MRZ lines (bottom "P<LAO...<<" zone, ICAO 9303)
                        │     ├─ fix OCR confusions per field type (0↔O, 1↔I, 5↔S, 8↔B ...)
                        │     └─ validate fields with check digits (weights 7-3-1)
                        └─► printed fields: find label ("Surname", "Date of birth" ...)
                              and read the text under it (fills what the MRZ lacks)
```

Supported MRZ formats: TD3 (passport, 2×44), TD2 (2×36), TD1 (ID card, 3×30).
If only the MRZ name line is readable (for example when line 2 is hidden), the name still
comes from the MRZ and the other fields come from the printed text.
Using many video frames instead of one makes the match robust to blur and head pose.
## Setup

```bash
pip install -r requirements.txt
```

The two face models are included in `models/`. If they are missing, run `python download_models.py`.
Install only one OpenCV package. If `opencv-python` is already installed, either keep it and
install rapidocr with `pip install rapidocr --no-deps`, or uninstall it and use
`opencv-python-headless` from requirements.txt.

### Deploy on Streamlit Community Cloud
1. Push this repo to GitHub.
2. Go to https://share.streamlit.io, click **Create app**, pick the repo, branch `main`,
   and set the main file to `app.py`.
3. Deploy. Step 3 uses the document images committed in the `documents/` folder.

## Run the UI

```bash
python -m streamlit run app.py
```

1. **Step 1:** upload one or more photos of the person.
2. **Step 2:** upload the video and click **Search person in video**. You get the appearance
   segments (start/end time, similarity, box), thumbnails, a timeline and an annotated video.
3. **Step 3:** the app compares the reference photo from step 1 with the face on every
   document image in the `documents/` folder and shows only the documents that match, with
   the document image and any fields it could read (passport MRZ / printed English text).
   To add a person, put their document image in `documents/`.

## Command line

```bash
python face_search.py --ref person.jpg --video clip.mp4 --out result.mp4 --step 5
```

## Tuning

- **Threshold**: raise it if other people get matched, lower it if the person is missed.
- **Every N-th frame**: 1 is most accurate, 5–10 is much faster.
- **Processing width**: increase it (960/1280) when faces are small or far from the camera.

## Files

- `face_search.py`: detection/recognition engine plus the CLI
- `document_id.py`: document reader (face, OCR, MRZ parsing and check digits).
  Test it with `python document_id.py passport.jpg`
- `app.py`: Streamlit user interface
- `download_models.py`: fetches the pretrained models
- `models/`: ONNX model files
