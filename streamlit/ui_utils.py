import numpy as np
import pandas as pd
from scipy.signal import welch

# ---- must match training ----
CHANNELS = ["Fp1","Fp2","F3","F4","Fz","Pz"]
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

def load_eeg_from_streamlit(uploaded_file):
    df = pd.read_csv(uploaded_file, skiprows=lambda x: x < 40 and not uploaded_file.getvalue().decode().split("\n")[x].startswith("pkt_num"))
    return df[CHANNELS].to_numpy().T

def bandpower(x, fs, low, high):
    nperseg = min(256, len(x))
    f, Pxx = welch(x, fs=fs, nperseg=nperseg)
    mask = (f >= low) & (f <= high)
    if not np.any(mask):
        return 0.0
    return np.trapz(Pxx[mask], f[mask])

def extract_features(arr):
    win = int(WINDOW_SEC * SAMPLE_RATE)
    step = int(STEP_SEC * SAMPLE_RATE)

    feats = []
    band_list = list(BANDS.values())

    for start in range(0, arr.shape[1] - win + 1, step):
        w = arr[:, start:start+win]

        bp_all = []
        for ch in range(len(CHANNELS)):
            for (low, high) in band_list:
                bp_all.append(bandpower(w[ch], SAMPLE_RATE, low, high))

        ratio_features = []
        for ch in range(len(CHANNELS)):
            base = ch * len(band_list)
            delta, theta, alpha, beta, gamma = bp_all[base:base+5]

            ab = (alpha / beta) if beta > 0 else 0
            ta = (theta / alpha) if alpha > 0 else 0

            ratio_features.extend([ab, ta])

        feats.append(bp_all + ratio_features)

    return np.array(feats)
