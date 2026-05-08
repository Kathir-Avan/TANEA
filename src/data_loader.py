"""
data_loader.py
==============
Synthetic physiological time-series data generator and loader.

Generates realistic vital-sign sequences with labeled abnormalities:
  - Normal
  - Fever
  - Hypoxia
  - Cardiac Anomaly
  - Hypotension

Author : TANEA Project (Meta ML Engineering Style)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os
import joblib

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
FEATURES = ["heart_rate", "spo2", "body_temp", "resp_rate", "systolic_bp"]

CLASS_NAMES = {
    0: "Normal",
    1: "Fever",
    2: "Hypoxia",
    3: "Cardiac_Anomaly",
    4: "Hypotension",
}

# Normal physiological ranges
NORMAL_RANGES = {
    "heart_rate":   (60,  100),   # bpm
    "spo2":         (96,  100),   # %
    "body_temp":    (36.1, 37.2), # °C
    "resp_rate":    (12,   20),   # breaths/min
    "systolic_bp":  (110, 130),   # mmHg
}


# ──────────────────────────────────────────────
# Noise / Signal helpers
# ──────────────────────────────────────────────
def _add_noise(signal: np.ndarray, scale: float = 0.02) -> np.ndarray:
    """Add Gaussian noise proportional to signal magnitude."""
    return signal + np.random.normal(0, scale * np.abs(signal.mean()), signal.shape)


def _smooth(signal: np.ndarray, window: int = 5) -> np.ndarray:
    """Moving-average smoothing."""
    kernel = np.ones(window) / window
    return np.convolve(signal, kernel, mode="same")


# ──────────────────────────────────────────────
# Per-class signal generators
# ──────────────────────────────────────────────
def _generate_normal(T: int) -> dict:
    hr   = _smooth(_add_noise(np.full(T, np.random.uniform(65, 90)), 0.03))
    spo2 = _smooth(_add_noise(np.full(T, np.random.uniform(97, 99.5)), 0.005))
    temp = _smooth(_add_noise(np.full(T, np.random.uniform(36.3, 37.1)), 0.01))
    rr   = _smooth(_add_noise(np.full(T, np.random.uniform(13, 18)), 0.05))
    sbp  = _smooth(_add_noise(np.full(T, np.random.uniform(112, 128)), 0.02))
    return dict(heart_rate=hr, spo2=spo2, body_temp=temp, resp_rate=rr, systolic_bp=sbp)


def _generate_fever(T: int) -> dict:
    temp = _smooth(_add_noise(np.linspace(37.5, np.random.uniform(38.5, 40.0), T), 0.02))
    hr   = _smooth(_add_noise(np.linspace(90, np.random.uniform(100, 130), T), 0.04))
    spo2 = _smooth(_add_noise(np.full(T, np.random.uniform(95, 97.5)), 0.01))
    rr   = _smooth(_add_noise(np.linspace(18, np.random.uniform(22, 28), T), 0.05))
    sbp  = _smooth(_add_noise(np.full(T, np.random.uniform(105, 120)), 0.02))
    return dict(heart_rate=hr, spo2=spo2, body_temp=temp, resp_rate=rr, systolic_bp=sbp)


def _generate_hypoxia(T: int) -> dict:
    spo2 = _smooth(_add_noise(np.linspace(95, np.random.uniform(80, 92), T), 0.01))
    hr   = _smooth(_add_noise(np.linspace(80, np.random.uniform(100, 130), T), 0.04))
    temp = _smooth(_add_noise(np.full(T, np.random.uniform(36.0, 37.2)), 0.01))
    rr   = _smooth(_add_noise(np.linspace(18, np.random.uniform(25, 35), T), 0.06))
    sbp  = _smooth(_add_noise(np.full(T, np.random.uniform(100, 120)), 0.02))
    return dict(heart_rate=hr, spo2=spo2, body_temp=temp, resp_rate=rr, systolic_bp=sbp)


def _generate_cardiac(T: int) -> dict:
    """Irregular HR with possible spikes."""
    base_hr = np.random.uniform(110, 150)
    spike   = np.zeros(T)
    n_spikes = np.random.randint(3, 8)
    for _ in range(n_spikes):
        idx = np.random.randint(0, T)
        width = np.random.randint(2, 5)
        spike[max(0, idx-width):min(T, idx+width)] = np.random.uniform(20, 50)
    hr   = _smooth(_add_noise(np.full(T, base_hr) + spike, 0.05))
    spo2 = _smooth(_add_noise(np.full(T, np.random.uniform(92, 96)), 0.01))
    temp = _smooth(_add_noise(np.full(T, np.random.uniform(36.2, 37.2)), 0.01))
    rr   = _smooth(_add_noise(np.full(T, np.random.uniform(18, 24)), 0.05))
    sbp  = _smooth(_add_noise(np.linspace(130, np.random.uniform(140, 180), T), 0.03))
    return dict(heart_rate=hr, spo2=spo2, body_temp=temp, resp_rate=rr, systolic_bp=sbp)


def _generate_hypotension(T: int) -> dict:
    sbp  = _smooth(_add_noise(np.linspace(110, np.random.uniform(70, 90), T), 0.03))
    hr   = _smooth(_add_noise(np.linspace(70, np.random.uniform(100, 120), T), 0.04))
    spo2 = _smooth(_add_noise(np.full(T, np.random.uniform(94, 97)), 0.01))
    temp = _smooth(_add_noise(np.full(T, np.random.uniform(35.5, 36.5)), 0.01))
    rr   = _smooth(_add_noise(np.full(T, np.random.uniform(16, 22)), 0.05))
    return dict(heart_rate=hr, spo2=spo2, body_temp=temp, resp_rate=rr, systolic_bp=sbp)


_GENERATORS = {
    0: _generate_normal,
    1: _generate_fever,
    2: _generate_hypoxia,
    3: _generate_cardiac,
    4: _generate_hypotension,
}


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────
def generate_dataset(
    n_samples: int = 2000,
    time_steps: int = 50,
    seed: int = 42,
    save_path: str = "data/dataset.csv",
) -> pd.DataFrame:
    """
    Generate a synthetic physiological dataset.

    Returns a DataFrame with columns:
        sample_id, timestep, heart_rate, spo2, body_temp,
        resp_rate, systolic_bp, label, binary_label
    """
    np.random.seed(seed)
    rows = []

    # Balanced class distribution
    per_class = n_samples // len(_GENERATORS)
    for label, gen_fn in _GENERATORS.items():
        for s in range(per_class):
            signals = gen_fn(time_steps)
            for t in range(time_steps):
                row = {
                    "sample_id":   label * per_class + s,
                    "timestep":    t,
                    "heart_rate":  float(signals["heart_rate"][t]),
                    "spo2":        float(signals["spo2"][t]),
                    "body_temp":   float(signals["body_temp"][t]),
                    "resp_rate":   float(signals["resp_rate"][t]),
                    "systolic_bp": float(signals["systolic_bp"][t]),
                    "label":       label,
                    "binary_label": 0 if label == 0 else 1,
                }
                rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"[DataLoader] Dataset saved → {save_path}  |  samples={n_samples}  |  timesteps={time_steps}")
    return df


def load_sequences(
    csv_path: str = "data/dataset.csv",
    time_steps: int = 50,
    task: str = "multiclass",   # "binary" | "multiclass"
    val_size: float = 0.15,
    test_size: float = 0.15,
    scaler_path: str = "models/scaler.pkl",
) -> dict:
    """
    Load CSV → reshape into (N, T, F) arrays → split → normalize.

    Returns dict with keys:
        X_train, X_val, X_test, y_train, y_val, y_test, scaler, class_names
    """
    df = pd.read_csv(csv_path)

    # ── Handle missing values
    df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())

    # ── Group by sample_id → (N, T, F)
    n_samples  = df["sample_id"].nunique()
    n_features = len(FEATURES)
    label_col  = "binary_label" if task == "binary" else "label"

    X = np.zeros((n_samples, time_steps, n_features), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.int64)

    for i, (sid, grp) in enumerate(df.groupby("sample_id")):
        grp = grp.sort_values("timestep")
        X[i] = grp[FEATURES].values[:time_steps]
        y[i] = grp[label_col].iloc[0]

    # ── Train / Val / Test split (stratified)
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_size / (1 - test_size), stratify=y_tv, random_state=42
    )

    # ── Normalize (fit on train, transform all)
    scaler = StandardScaler()
    orig_shape = X_train.shape
    X_train_flat = X_train.reshape(-1, n_features)
    scaler.fit(X_train_flat)

    def transform(arr):
        s = arr.shape
        return scaler.transform(arr.reshape(-1, n_features)).reshape(s)

    X_train = transform(X_train)
    X_val   = transform(X_val)
    X_test  = transform(X_test)

    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)

    print(
        f"[DataLoader] X_train={X_train.shape}  X_val={X_val.shape}  X_test={X_test.shape}"
    )
    return dict(
        X_train=X_train, X_val=X_val, X_test=X_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
        scaler=scaler,
        class_names=CLASS_NAMES,
        n_classes=len(CLASS_NAMES) if task == "multiclass" else 2,
        n_features=n_features,
        time_steps=time_steps,
    )
