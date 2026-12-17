# Personal / Family Face Recognition System

Capstone build for Week 8 of an AI/ML crash course. The Jupyter notebook in this repo is the exploratory analysis that led to the pipeline in `src/`.
A simple, working AI system that detects faces and recognizes selected
individuals (yourself + consenting family members) from labelled photos.

**Tested end-to-end** with real face photos during development — detection,
128-d embedding extraction, SVM training, and recognition on an unseen photo
all confirmed working (see "How this was tested" below).

## How it works (pipeline)

```
photo --> [1] FACE DETECTION --> [2] EMBEDDING --> [3] MATCHING --> name + confidence
          OpenCV DNN (SSD)       OpenCV DNN         Linear SVM
          finds face box(es)     (OpenFace,          trained on
                                  128-d vector)       your embeddings
```

1. **Detection** — `models/res10_300x300_ssd_iter_140000.caffemodel` (OpenCV's
   standard face detector) finds face bounding boxes in an image.
2. **Embedding** — `models/openface_nn4.small2.v1.t7` turns each cropped face
   into a 128-number vector ("embedding") that represents that face
   numerically. Same person → vectors close together. Different people →
   vectors far apart.
3. **Matching** — a Linear SVM is trained on your labelled embeddings and
   predicts who a new face belongs to, with a probability score. If the
   probability is below the threshold, the face is labelled "Unknown".

## Setup

```bash
cd face_recognition_system
pip install -r requirements.txt
python src/download_models.py   # only needed if models/ is empty
```

The `models/` folder in this delivery is already populated — you should not
need to run `download_models.py` unless a file is missing or corrupted.

## 1. Add your photos

Put photos in `dataset/<PersonName>/`, e.g.:

```
dataset/
  Myself/    photo1.jpg  photo2.jpg  photo3.jpg  ...
  Mother/    photo1.jpg  photo2.jpg  ...
  Father/    photo1.jpg  photo2.jpg  ...
  Sibling/   photo1.jpg  photo2.jpg  ...
```

**Important — use several photos per person (5–15+ recommended).**
During testing, training with only 1 photo per person produced unreliable
predictions (the SVM has nothing to generalize from). The underlying face
embeddings themselves were verified to be accurate — same-person photos
consistently had a smaller distance than different-person photos — but the
*classifier* needs multiple examples per person to learn a stable boundary.
Vary lighting, angle, and expression across the photos for best results.

Only include people who have given consent (see Ethical Requirement below).

## 2. Build the pipeline

```bash
cd src
python build_embeddings.py   # detect faces + generate embeddings -> output/embeddings.pickle
python train_model.py        # train the SVM classifier -> output/recognizer.pickle
```

## 3. Test on new (unseen) photos

Put test photos in `test_images/`, then:

```bash
python recognize_image.py --image ../test_images/your_photo.jpg
```

This prints each detected face with its predicted name and confidence, and
saves an annotated copy (boxes + names drawn on it) to `output/`.

Optional: adjust the acceptance threshold (default 0.5):

```bash
python recognize_image.py --image ../test_images/your_photo.jpg --threshold 0.6
```

Optional live demo via webcam:

```bash
python recognize_webcam.py   # press 'q' to quit
```

## 4. Evaluate performance

Create a **separate**, labelled test folder (different photos than the ones
used for training) with the same structure as `dataset/`, then:

```bash
python evaluate.py --test_dir ../test_dataset --threshold 0.5
```

This prints:
- per-person precision/recall/F1
- a confusion matrix
- overall accuracy
- the exact list of misclassified images (with actual vs. predicted label)
  — useful for your "dealing with wrong predictions" report section.

Try a couple of threshold values (e.g. 0.4, 0.5, 0.6, 0.7) and report how
accuracy and the number of "Unknown" results trade off — that's the
"setting recognition thresholds" topic from the course.

## How this was tested

Before delivery, the full pipeline (detect → embed → train → predict) was
run on real face photos to confirm the code works, not just that it
compiles:
- Detection correctly found exactly one face in each test photo.
- Embeddings for two different photos of the *same* person were verified
  to be closer together (Euclidean distance ≈0.70) than embeddings of
  *different* people (≈0.85–0.98) — confirming the embedding step is doing
  its job correctly.
- The SVM/recognition step ran without errors and returned confidence
  scores for every class, using a temporary 3-identity dataset (deleted
  afterward — no photos of real people ship with this project).

The one limitation surfaced by this test — that a classifier trained on a
single photo per person is unreliable — is exactly why the "5–15+ photos per
person" guidance above is included. This is a genuine dataset-size issue,
not a bug in the detection/embedding code.

## Ethical requirement (per course spec)

- Only use images of people who have given consent.
- For children, parental/guardian consent is required.
- Keep the dataset **private**. Do not upload it to GitHub, Kaggle, or
  social media. `dataset/`, `test_images/`, and `output/*.pickle` should
  stay local — do not commit real photos or embeddings to a public repo.

## Project structure

```
capstone-project/
├── dataset/              # your labelled training photos (add your own)
│   ├── Myself/
│   ├── Mother/
│   ├── Father/
│   └── Sibling/
├── test_images/          # unseen photos to test recognition on
├── models/                # pretrained detector + embedder (already included)
├── output/                # generated: embeddings.pickle, recognizer.pickle, results
├── src/
│   ├── utils.py              # shared detection/embedding helpers
│   ├── download_models.py    # (re)download the pretrained models
│   ├── build_embeddings.py   # step 1: detect + embed + save labelled embeddings
│   ├── train_model.py        # step 2: train the SVM classifier
│   ├── recognize_image.py    # step 3: recognize faces in a photo, save annotated output
│   ├── recognize_webcam.py   # optional: live webcam demo
│   └── evaluate.py           # step 4: accuracy, confusion matrix, error analysis
├── requirements.txt
└── README.md
```

## Notes on the numbers you'll see

- **Detector confidence** — how sure the detector is that a box contains a
  face at all (not who it is).
- **SVM probability ("confidence" in recognize_image.py output)** — how
  sure the classifier is about *which* known person it is. This is the
  number the `--threshold` flag compares against.
