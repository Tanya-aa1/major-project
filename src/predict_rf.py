# predict_rf.py
import sys
import os
import numpy as np
import pandas as pd
from scipy.signal import welch
import joblib

# ----------------------------------------------------
# CONFIG (must match build_dataset.py exactly)
# ----------------------------------------------------
CHANNELS = ["Fp1", "Fp2", "F3", "F4", "Fz", "Pz"]
SAMPLE_RATE = 250
WINDOW_SEC = 4
STEP_SEC = 1

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45)
}

EMOTION_MAP = {
    0: "happy",
    1: "stressed",
    2: "calm",
    3: "focused"
}

# ----------------------------------------------------
# CSV LOADING (same fix as ui_utils)
# ----------------------------------------------------
def load_eeg_csv(path):
    with open(path, "r", errors="ignore") as f:
        lines = f.readlines()

    header_i = None
    for i, line in enumerate(lines[:60]):
        if line.startswith("pkt_num"):
            header_i = i
            break

    if header_i is None:
        raise ValueError("Header 'pkt_num' not found in CSV")

    df = pd.read_csv(path, header=header_i)
    return df[CHANNELS].to_numpy().T


# ----------------------------------------------------
# BANDPOWER
# ----------------------------------------------------
def bandpower(x, fs, low, high):
    nperseg = min(256, len(x))
    f, Pxx = welch(x, fs=fs, nperseg=nperseg)
    mask = (f >= low) & (f <= high)
    if not np.any(mask):
        return 0.0
    return np.trapz(Pxx[mask], f[mask])


# ----------------------------------------------------
# FEATURE EXTRACTION (42 features)
# ----------------------------------------------------
def extract_features(arr):
    win = int(WINDOW_SEC * SAMPLE_RATE)
    step = int(STEP_SEC * SAMPLE_RATE)

    feats = []
    band_list = list(BANDS.values())

    for start in range(0, arr.shape[1] - win + 1, step):
        w = arr[:, start:start+win]

        # 30 bandpowers
        bp_all = []
        for ch in range(len(CHANNELS)):
            for (low, high) in band_list:
                bp_all.append(bandpower(w[ch], SAMPLE_RATE, low, high))

        # 12 ratios
        ratio_features = []
        for ch in range(len(CHANNELS)):
            base = ch * len(band_list)
            delta, theta, alpha, beta, gamma = bp_all[base:base+5]

            ab = (alpha / beta) if beta > 0 else 0.0
            ta = (theta / alpha) if alpha > 0 else 0.0

            ratio_features.extend([ab, ta])

        feats.append(bp_all + ratio_features)

    return np.array(feats)


# ----------------------------------------------------
# MAIN
# ----------------------------------------------------
if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python src/predict_rf.py path/to/file.csv")
        sys.exit(1)

    csv_path = sys.argv[1]
    print("Reading CSV:", csv_path)

    arr = load_eeg_csv(csv_path)
    feats = extract_features(arr)
    print("Feature shape:", feats.shape)

    # Load scaler
    scaler_path = os.path.join("models", "scaler.save")
    scaler = joblib.load(scaler_path)
    feats_scaled = scaler.transform(feats)

    # Load RF
    model_path = os.path.join("models", "rf_model.pkl")
    rf = joblib.load(model_path)

    # Predict probabilities per window
    window_probs = rf.predict_proba(feats_scaled)
    avg = np.mean(window_probs, axis=0)

    result = int(np.argmax(avg))

    print("\nPredicted Emotion:", EMOTION_MAP[result])
    print("Probabilities:", avg)
