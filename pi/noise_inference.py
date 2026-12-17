#!/usr/bin/python3
"""SEAS noise inference (classifier v5): CED-tiny with two heads, 10 s recordings.

v5 = v4 + a second output: the 527 AudioSet classes (e.g. Silence, Speech, Wind noise, Rain), kept from the
pretrained CED-tiny while the 19-class head was trained on Kampala. When the AudioSet head says "Silence" with probability >= 0.5 the API
gets "Quiet (silence)" + that probability instead of a forced class; otherwise it gets
"Category (class, AudioSet top label)", e.g. "Establishments (religious-venue, Speech)", + the category probability. The
AudioSet top 3 and the silence probability are logged locally (logs/noise_v5.csv).


Same cycle and API endpoint as v3. Changes from v3:
- model: seas_noise_classifier_v4.tflite (input = 64-bin log-mel in dB, computed by fbank_np.ced_input)
- 10 s recordings (the model was trained on 10.24 s windows; 4 s costs ~25 points of accuracy)
- inference_class is "Category (class)", e.g. "Traffic (boda-boda-motorcycle)", and inference_probability is the
  category probability (sum of its classes); class probability + top-3 are logged locally to logs/noise_v4.csv

DRY_RUN=1 python3 noise_inference_v5.py   -> one cycle, no upload, then exit.
"""
import csv
import datetime
import fcntl
import math
import os
import subprocess
import sys
import time

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly
from tflite_runtime.interpreter import Interpreter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fbank_np as F  # noqa: E402

# — endpoints & device ID (unchanged) —
AUDIO_ENDPOINT     = "https://noise-api.sunbird.ai/audio"
INFERENCE_ENDPOINT = "https://noise-api.sunbird.ai/device_metrics/sound-inference-data/"
DEVICE_ID          = os.environ.get("SEAS_DEVICE_ID", "SEAS-UNSET")   # set by install.sh

UPLOAD_AUDIO = False                       # audio never leaves the device
SEND_AUDIOSET = True                       # add the AudioSet top label: "Category (class, AudioSet label)"
QUIET_THRESHOLD = 0.5                      # AudioSet "Silence" >= this -> API gets "Quiet (silence)"
SEND_CATEGORY = True                       # API gets "Category (class)" + the category probability
DRY_RUN = os.environ.get("DRY_RUN") == "1"  # one cycle, no uploads, own file names/log

# — 19 classes in model output order (alphabetical) and their categories —
CATEGORY = {
    "car-or-truck": "Traffic", "motorvehicle-horn": "Traffic", "car-alarm": "Traffic",
    "boda-boda-motorcycle": "Traffic", "motorvehicle-siren": "Traffic",
    "crowd-noise": "Human Activity", "hawker-vendor": "Human Activity",
    "street-preacher": "Human Activity", "herbalists": "Human Activity",
    "school": "Establishments", "religious-venue": "Establishments",
    "bar-restaurant-nightclub": "Establishments",
    "construction-site": "Industrial", "fabrication-workshop": "Industrial", "generator": "Industrial",
    "mobile-music": "Entertainment", "community-radio": "Entertainment",
    "animal": "Miscellaneous", "other": "Miscellaneous",
}
CLASS_NAMES = sorted(CATEGORY)
CATEGORIES = sorted(set(CATEGORY.values()))
CAT_INDEX = np.array([CATEGORIES.index(CATEGORY[c]) for c in CLASS_NAMES])

BASE         = "/home/pi/environmentsensor"
MODEL_PATH   = f"{BASE}/quantizedmodels/seas_noise_classifier_v5.tflite"
AS_LABELS    = f"{BASE}/quantizedmodels/audioset_labels.txt"
COUNTER_FILE = f"{BASE}/scripts/counter.txt"
LOG_CSV      = f"{BASE}/logs/noise_v5_dryrun.csv" if DRY_RUN else f"{BASE}/logs/noise_v5.csv"

RECORD_SECONDS   = 10
SAMPLE_RATE      = 44100
TARGET_SR        = 16000
ARECORD_DEV      = "plug:dmic_sv"
INTERVAL_SECONDS = 60
MIC_LOCK         = "/tmp/seas-mic.lock"   # shared with env_logger.py
# Mic-fault guard: with the mic missing or disconnected the I2S driver still delivers a
# flat (all-zero or near-zero) stream, which the model happily labels. Skip the upload then.
MIN_RMS_DBFS     = -90.0                   # a quiet night field site is far above this
_last_digest     = None


def load_audio(path):
    w, sr = sf.read(path, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        w = resample_poly(w, TARGET_SR // g, sr // g)
    return w.astype(np.float32)


AS_NAMES = open(AS_LABELS).read().splitlines() if os.path.exists(AS_LABELS) else [str(i) for i in range(527)]


def load_model():
    it = Interpreter(model_path=MODEL_PATH, num_threads=4)
    it.allocate_tensors()
    return it


def run_inference(it, path):
    """-> (19-class probabilities, 527 AudioSet probabilities), averaged over the model's windows.
    Outputs are told apart by size, since TFLite may reorder them."""
    inp = it.get_input_details()[0]
    outs = {int(o["shape"][-1]): o["index"] for o in it.get_output_details()}
    ps, qs = [], []
    for win in F.ced_windows(load_audio(path)):
        it.set_tensor(inp["index"], F.ced_input(win))
        it.invoke()
        lg = it.get_tensor(outs[19]).reshape(-1)
        e = np.exp(lg - lg.max())
        ps.append(e / e.sum())
        if 527 in outs:
            qs.append(1.0 / (1.0 + np.exp(-it.get_tensor(outs[527]).reshape(-1))))
    return np.mean(ps, axis=0), (np.mean(qs, axis=0) if qs else None)


def short_label(name):
    """AudioSet name -> API-safe short form: 'Male speech, man speaking' -> 'Male speech',
    'Wind noise (microphone)' -> 'Wind noise' (no commas or brackets inside our brackets)."""
    return name.split(",")[0].split("(")[0].strip()


def audioset_top3(q):
    if q is None:
        return [("", 0.0)] * 3
    return [(AS_NAMES[k], float(q[k])) for k in np.argsort(-q)[:3]]


def summarise(probs):
    top = np.argsort(-probs)[:3]
    cat_p = np.array([probs[CAT_INDEX == j].sum() for j in range(len(CATEGORIES))])
    c = int(cat_p.argmax())
    return {"class": CLASS_NAMES[top[0]], "prob": float(probs[top[0]]),
            "category": CATEGORIES[c], "category_prob": float(cat_p[c]),
            "top3": [(CLASS_NAMES[k], float(probs[k])) for k in top]}


def log_local(fname, s, infer_s):
    new = not os.path.exists(LOG_CSV)
    os.makedirs(os.path.dirname(LOG_CSV), exist_ok=True)
    with open(LOG_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_utc", "audio_name", "class", "prob", "category", "category_prob",
                        "top2", "top2_prob", "top3", "top3_prob", "infer_s",
                        "as1", "as1_prob", "as2", "as2_prob", "as3", "as3_prob", "silence_prob"])
        (c2, p2), (c3, p3) = s["top3"][1], s["top3"][2]
        a = [x for k, p in s["audioset"] for x in (k, f"{p:.4f}")]
        w.writerow([datetime.datetime.utcnow().replace(microsecond=0).isoformat() + "Z", fname,
                    s["class"], f"{s['prob']:.4f}", s["category"], f"{s['category_prob']:.4f}",
                    c2, f"{p2:.4f}", c3, f"{p3:.4f}", f"{infer_s:.2f}"] + a + [f"{s['silence']:.4f}"])


def mic_fault(path):
    """Return a reason string if the clip looks like no microphone, else None."""
    global _last_digest
    w = load_audio(path)
    if w.size == 0:
        return "empty recording"
    x = w - float(np.mean(w))
    rms = float(np.sqrt(np.mean(x * x)))
    rms_db = 20 * math.log10(rms) if rms > 0 else -math.inf
    if rms_db < MIN_RMS_DBFS:
        return f"flat signal ({rms_db:.1f} dBFS)"
    digest = hash(w[: SAMPLE_RATE].tobytes())
    repeat = digest == _last_digest
    _last_digest = digest
    if repeat:
        return "identical to previous clip"
    return None


def get_and_update_counter():
    today = datetime.datetime.now().strftime("%Y-%m-%d")
    cnt = 1
    if os.path.exists(COUNTER_FILE):
        try:
            prev_date, prev_cnt = open(COUNTER_FILE).read().strip().split(",", 1)
            cnt = int(prev_cnt) + 1 if prev_date == today else 1
        except Exception:
            cnt = 1
    with open(COUNTER_FILE, "w") as f:
        f.write(f"{today},{cnt}")
    return cnt, today


def main(it):
    if DRY_RUN:  # don't touch the live service's counter or file names
        fname = "dryrun_v5.wav"
    else:
        count, _ = get_and_update_counter()
        fname = f"{count}.wav"
    try:
        try:
            with open(MIC_LOCK, "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                subprocess.run(["arecord", "-D", ARECORD_DEV, "-c1", "-r", str(SAMPLE_RATE),
                                "-f", "S16_LE", "-t", "wav", "-d", str(RECORD_SECONDS),
                                "-V", "mono", "-v", fname], check=True)
            print(f"[INFO] Recorded {fname}")
        except subprocess.CalledProcessError as e:
            print("ERROR: Recording failed:", e)
            return

        fault = mic_fault(fname)
        if fault:
            print(f"[WARN] MIC FAULT: {fault}; clip not classified or uploaded")
            return

        t = time.perf_counter()
        probs, q = run_inference(it, fname)
        s = summarise(probs)
        s["audioset"] = audioset_top3(q)
        s["silence"] = float(q[AS_NAMES.index("Silence")]) if q is not None and "Silence" in AS_NAMES else 0.0
        infer_s = time.perf_counter() - t
        print(f"[INFO] Inferred class: {s['class']} ({s['prob']:.4f}) | category: {s['category']} "
              f"({s['category_prob']:.4f}) | top3: " + ", ".join(f"{c} {p:.2f}" for c, p in s["top3"])
              + f" | AudioSet: " + ", ".join(f"{k} {p:.2f}" for k, p in s["audioset"]) + f" | {infer_s:.1f}s")
        log_local(fname, s, infer_s)

        if DRY_RUN:
            print("[INFO] DRY_RUN: uploads skipped")
            return

        if UPLOAD_AUDIO:
            try:
                with open(fname, "rb") as f:
                    resp = requests.post(AUDIO_ENDPOINT, files={"audio": (fname, f, "audio/wav")},
                                         data={"time_recorded": datetime.datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
                                               "device": DEVICE_ID}, timeout=60)
                resp.raise_for_status()
                print("[INFO] Audio uploaded")
            except Exception as e:
                print("ERROR uploading audio:", e)

        try:
            if s["silence"] >= QUIET_THRESHOLD:  # no clear source: don't force one of the 19 classes
                label, prob = "Quiet (silence)", s["silence"]
            elif SEND_CATEGORY:  # "Category (class, AudioSet top label)", with the category probability
                extra = f", {short_label(s['audioset'][0][0])}" if SEND_AUDIOSET and s["audioset"][0][0] else ""
                label, prob = f"{s['category']} ({s['class']}{extra})", s["category_prob"]
            else:
                label, prob = s["class"], s["prob"]
            payload = {"device": DEVICE_ID, "inference_probability": prob,
                       "inference_class": label, "inferred_audio_name": fname}
            resp2 = requests.post(INFERENCE_ENDPOINT, json=payload, timeout=10)
            print(f"[DEBUG] Sent {label} ({prob:.4f}); upload code: {resp2.status_code} {resp2.text[:200]}")
            resp2.raise_for_status()
            print("[INFO] Inference data uploaded")
        except Exception as e:
            print("ERROR uploading inference:", e)
    finally:
        try:
            os.remove(fname)
            print(f"[INFO] Removed {fname}")
        except OSError as e:
            print("WARNING: Could not remove file:", e)


if __name__ == "__main__":
    it = load_model()
    if DRY_RUN:
        main(it)
        sys.exit(0)
    try:
        while True:
            try:
                main(it)
            except Exception as e:
                print("ERROR in inference cycle:", e)
            time.sleep(INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("\nExiting on user request.")
