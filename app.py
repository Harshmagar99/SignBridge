import base64
import csv
import json
import re
import uuid
from contextlib import closing
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.core import COLUMNS, CSV, DATA, MODEL, Gate, normalize, probabilities
from src.train_lstm import MOTION, LABELS

st.set_page_config(page_title="SignBridge", page_icon="🤟", layout="wide")
s = st.session_state
for key, value in dict(active=False, gate=Gate()).items():
    s.setdefault(key, value)


def stop():
    s.active = False
    s.gate = Gate()


@st.cache_resource
def load_model(version):
    return joblib.load(MODEL)


@st.cache_resource
def load_motion(version):
    from tensorflow.keras.models import load_model
    return load_model(MOTION, compile=False), json.loads(LABELS.read_text())["labels"]


st.sidebar.title("🤟 SignBridge")
pages = ["Home", "Live recognition", "Learn", "Record signs", "Model performance", "About"]
page = st.sidebar.radio("Workspace", pages, index=1, key="page", on_change=stop)
camera = st.sidebar.number_input("Camera number", 0, 9, 0, on_change=stop)
threshold = st.sidebar.slider("Minimum confidence (%)", 50, 100, 85, on_change=stop)/100
st.sidebar.caption("Local camera  ·  One hand  ·  ASL")
if not MODEL.exists():
    st.info("Run python -m src.setup_model or use the Windows launcher to install the bundled model.")
    st.stop()
model, report = load_model(MODEL.stat().st_mtime_ns)
letters = [v for v in model.classes_ if v != "UNKNOWN"]


def go(name):
    stop()
    s.page = name


if page == "Home":
    st.caption("SIGNBRIDGE    /    ASL FINGERSPELLING")
    st.title("Identify ASL letters and signs")
    st.write("Show one hand to see the current sign and confidence.")
    st.button("Open live recognition →", type="primary", on_click=go, args=(pages[1],))
    for col, title, detail, target in zip(st.columns(3),
            ["Practice", "Personalize", "Measure"],
            ["Choose a sign and get live feedback.", "Record your own gestures and retrain.",
             "Explore errors and compare classifiers."], pages[2:5]):
        with col.container(border=True):
            st.subheader(title)
            st.write(detail)
            st.button(target, on_click=go, args=(target,))
    st.caption("Available static signs")
    st.code("  ".join(letters))
    st.info("J and Z require motion. Use Record signs to collect isolated movements.")
    st.stop()

st.title(page)
if page == "About":
    st.write("SignBridge recognizes isolated hand shapes and optionally short movements. "
             "It cannot interpret continuous ASL, facial grammar or two-handed signs.")
    st.write("OpenCV → MediaPipe Hands → wrist-relative coordinates → classifier → sign label")
    st.write("Camera frames stay on this computer. Recording saves coordinates and the participant code.")
    st.markdown("Starter data by [Siruyy](https://huggingface.co/datasets/Siruyy/asl-static-landmarks-v1) "
                "under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
                "Coordinates were restored, normalized and filtered assuming alphabetical class IDs.")
    if report.get("benchmarks"):
        st.write("Training also uses hand landmarks extracted from the local ASL Alphabet photos.")
    st.stop()

if page == "Model performance":
    if report.get("benchmarks"):
        st.subheader("Model comparison")
        st.caption("Accuracy and coverage are measured on detected hands. Coverage is the fraction "
                   "scoring at least 85%. The archive block contains 2,160 photos and the supplied "
                   "test set has 24 static letters. Signers may overlap across splits.")
        table = pd.DataFrame.from_dict(report["benchmarks"], orient="index")
        for column in table.columns:
            if column != "Detected":
                table[column] = table[column].map("{:.1%}".format)
        st.dataframe(table)
    st.subheader(report["name"] + " · starter benchmark")
    st.caption("Source test split, before personalization. Participant overlap is unknown. "
               "Scores use top predictions without the live confidence filter.")
    m = report["metrics"]
    for col, title, value in zip(st.columns(4), ["Accuracy", "Precision", "Recall", "F1"],
            [m["accuracy"]] + [m["macro avg"][i] for i in ("precision","recall","f1-score")]):
        col.metric(title, f"{value:.1%}")
    st.write(f"Mean classifier time {report['latency']:.2f} ms per sample · macro averages")
    accepted = report["confidence"] >= threshold
    st.write(f"At {threshold:.0%} confidence, {accepted.sum()} of {len(accepted)} samples "
             f"pass ({accepted.mean():.1%}). Lower scores appear as low-confidence guesses in live recognition.")
    if accepted.any():
        st.caption(f"Accuracy among accepted samples {report['correct'][accepted].mean():.1%}")
    if report.get("benchmarks"):
        st.caption("Validation macro F1 gives equal weight to the starter and archive sets.")
    st.dataframe(pd.Series(report["validation"], name="Validation macro F1"))
    st.subheader("Confusion matrix")
    st.caption("Rows show actual letters. Columns show predictions.")
    labs = report["labels"]
    st.dataframe(pd.DataFrame(report["matrix"], index=labs, columns=labs).style.background_gradient(axis=None))
    st.subheader("Training samples in the active model")
    st.bar_chart(pd.Series(report["counts"]))
    if LABELS.exists():
        st.metric("Motion test accuracy", f"{json.loads(LABELS.read_text())['accuracy']:.1%}")
    st.stop()

record = page == "Record signs"
practice = page == "Learn"
motion = False
if record:
    if "saved" in s:
        st.success(f"Saved 30 frames for {s.pop('saved')}.")
    motion = st.radio("Capture", ["Static", "Motion"], horizontal=True) == "Motion"
    participant = st.text_input("Participant code", "P01").strip()
    label = st.text_input("Sign label", "J" if motion else "A", key=f"name{motion}").strip().upper()
    if not re.fullmatch("[A-Za-z0-9_-]{1,32}", participant) or not re.fullmatch("[A-Z ]{1,32}", label):
        st.warning("Use a simple participant code and letters or spaces for the label.")
        st.stop()
    if not motion and label in ("J","Z"):
        st.warning("Choose Motion for J or Z.")
        st.stop()
    if motion:
        dest = DATA / "sequences" / ("id_" + participant) / label
        st.write(f"{len(list(dest.glob('*.npy')))} clips here. Record 30 consecutive frames per clip.")
        st.caption("Train with python -m src.train_lstm after collecting all motions from 3+ people.")
    else:
        st.caption("Hold the sign for 30 frames. Use UNKNOWN for unrelated gestures.")
        if CSV.exists():
            st.write(pd.read_csv(CSV, keep_default_na=False).label.value_counts().to_dict())
            if not (DATA / "X_train.npy").exists():
                st.info("Run python -m src.download_starter before retraining. See README for the combined model.")
            elif st.button("Retrain static model"):
                from src.train_model import train
                with st.spinner("Training…"):
                    train()
                st.success("Model updated. Open Live recognition to use it.")
    start = st.button("Record 30 frames", type="primary")
elif practice:
    target = st.selectbox("Practice a hand shape", letters, on_change=stop)
    st.markdown("[View the ASL alphabet at Lifeprint](https://www.lifeprint.com/asl101/topics/wallpaper1.htm)")
else:
    if MOTION.exists() and LABELS.exists():
        motion = st.radio("Mode", ["Static", "Motion"], horizontal=True, on_change=stop) == "Motion"
    if motion:
        net, vocabulary = load_motion(MOTION.stat().st_mtime_ns)
        st.write("Show one movement for 30 frames, then lower your hand. " + ", ".join(vocabulary))

if not record:
    def toggle():
        if s.active:
            stop()
        else:
            s.active = True

    st.button("Stop camera" if s.active else "Start camera", type="primary", on_click=toggle)
    start = s.active
else:
    st.button("Cancel recording")

left, panel = st.columns([3, 2])
left.caption(f"CAMERA {camera}  ·  {'LIVE' if start else 'OFF'}")
preview = left.empty()
right = panel.container(border=True)
right.subheader("Recording" if record else "Recognition")
status = right.empty()
confidence = right.empty()
timing = right.empty()
feedback = right.empty()
right.caption("Keep one hand in view, including your wrist and fingertips.")
if not start:
    preview.markdown("""
        <div style="aspect-ratio:4/3;display:grid;place-content:center;text-align:center;
                    border:1px solid #374b60;border-radius:14px;background:#101e2e;color:#cbdbea">
          <svg style="margin:0 auto 14px" width="58" height="48" viewBox="0 0 58 48"
               fill="none" stroke="#47ddb0" stroke-width="3" stroke-linejoin="round">
            <rect x="3" y="9" width="34" height="30" rx="6"/>
            <path d="M37 20L54 11V37L37 28Z"/>
          </svg>
          <strong>Camera preview</strong>
          <small>Camera off</small>
        </div>""", unsafe_allow_html=True)
    status.write("Select Record 30 frames to begin." if record else
                 "Select Start camera to see your hand and its tracking points.")
    if not record:
        confidence.progress(0, text="Confidence —")
    st.stop()

preview.info("Opening camera…")
import cv2
from src.camera import frames
clip = []
locked = False
previous = perf_counter()
try:
    with closing(frames(camera)) as stream:
        for image, points, t in stream:
            # Keep each frame in the UI update so the browser never needs a
            # second request for a short-lived Streamlit media URL.
            ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                    [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise RuntimeError("Could not encode the camera preview.")
            encoded = base64.b64encode(jpeg).decode("ascii")
            preview.image("data:image/jpeg;base64," + encoded, width="stretch")
            now = perf_counter()
            if record or motion:
                if points is None:
                    clip.clear()
                    locked = False
                    status.info("Show one hand to begin")
                    continue
                if locked:
                    continue
                clip.append(points)
                status.progress(len(clip)/30, text=f"{len(clip)} / 30 frames")
                if len(clip) < 30:
                    continue
                if record:
                    session = uuid.uuid4().hex
                    if motion:
                        dest.mkdir(parents=True, exist_ok=True)
                        np.save(dest / session, clip)
                    else:
                        with CSV.open("a", newline="") as file:
                            writer = csv.writer(file)
                            if file.tell() == 0:
                                writer.writerow(COLUMNS + ["label","participant","session"])
                            for row in clip:
                                writer.writerow([*row.flatten(), label, participant, session])
                    s.saved = label
                    st.rerun()
                probs = net(normalize(clip, True)[None], training=False).numpy()[0]
                guess = vocabulary[np.argmax(probs)]
                token = guess if max(probs) >= threshold and guess != "UNKNOWN" else None
                status.info(f"{token or 'Uncertain'} · {max(probs):.0%} · Lower hand")
                locked = True
            else:
                guess, score = None, 0.
                if points is not None:
                    probs = probabilities(model, normalize(points))
                    guess, score = model.classes_[np.argmax(probs)], max(probs)
                if practice:
                    token = s.gate.update(guess, score, now, threshold)
                    if token == target:
                        feedback.success(f"Matched {target}!")
                    elif token:
                        feedback.warning(f"Recognized {token}. Try {target} again.")
                if guess is None:
                    status.info("No hand detected")
                elif guess == "UNKNOWN":
                    status.info("Unrecognized sign")
                else:
                    title = "Detected sign" if score >= threshold else "Best guess (low confidence)"
                    status.metric(title, str(guess))
                confidence.progress(float(score), text=f"Confidence {score:.1%}")
                timing.caption(f"{1/max(now-previous,.001):.0f} FPS  ·  "
                               f"{(perf_counter()-t)*1000:.0f} ms")
                previous = now
except RuntimeError as error:
    stop()
    st.error(str(error))
