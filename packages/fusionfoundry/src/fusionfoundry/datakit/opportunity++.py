"""Opportunity++ dataset loading and preprocessing utilities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas import DataFrame, Series


SENSOR_LABEL_COLS: list[str] = [
    "Locomotion",
    "HL_Activity",
    "LL_Left_Arm",
    "LL_Left_Arm_Object",
    "LL_Right_Arm",
    "LL_Right_Arm_Object",
    "ML_Both_Arms",
]

HL_ACTIVITY_KEY: dict[int, str] = {
    0: "unlabeled",
    101: "relaxing",
    102: "coffee_time",
    103: "early_morning",
    104: "cleanup",
    105: "sandwich_time",
}

# Indices within sensor_features (0-indexed, after stripping the millisec column)
ACCEL_SLICE = slice(0, 36)  # 12 body-worn accelerometers × 3 axes
IMU_SLICE = slice(36, 133)  # IMUs: BACK, RUA, RLA, LUA, LLA, L/R-SHOE
LOC_SLICE = slice(230, 242)  # 4 UWB location tags × 3 coords (mm)

SENSOR_HZ: int = 30
POSE_FPS: int = 10
CONF_THRESHOLD: float = 0.2


def parse_sensor_file(path: Path) -> tuple[Series, DataFrame, DataFrame, Series]:
    """Load a sensor .txt file and split into timestamps, features, and labels.

    Args:
        path: Path to a ``*sensors_data.txt`` file.

    Returns:
        sensor_ms:       Millisecond timestamps, shape (T,).
        sensor_features: Raw sensor channels (242 cols), shape (T, 242).
        sensor_labels:   Activity label columns (7 cols), shape (T, 7).
        sensor_nan_mask: True where every channel is valid at that timestep, shape (T,).
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, na_values=["NaN"], engine="python")
    sensor_ms = df.iloc[:, 0].rename("millisec")
    sensor_features = df.iloc[:, 1:243].copy()  # (T, 242)
    sensor_labels = df.iloc[:, 243:].copy()  # (T, 7)
    sensor_labels.columns = SENSOR_LABEL_COLS
    sensor_nan_mask = sensor_features.notna().all(axis=1)
    return sensor_ms, sensor_features, sensor_labels, sensor_nan_mask


def parse_pose_file(
    path: Path,
    conf_threshold: float = CONF_THRESHOLD,
) -> tuple[DataFrame, np.ndarray, list[str], list[str]]:
    """Load a pose CSV and select the best detection per frame.

    Keeps ``Participant == 1`` rows only, de-duplicates by ``Frame_Number``
    retaining the highest mean keypoint confidence, and adds a ``millisec``
    column assuming 10 FPS (frame N → N × 100 ms).

    Args:
        path:           Path to a ``*pose.csv`` file.
        conf_threshold: Keypoint is marked visible when confidence exceeds this value.

    Returns:
        pose_best:  One row per frame, sorted by ``Frame_Number``.
        pose_mask:  Bool visibility mask, shape (T_p, 25); True = keypoint detected.
        xy_cols:    Column names for the (x, y) keypoint coordinates.
        conf_cols:  Column names for the per-keypoint confidence values.
    """
    df = pd.read_csv(path)
    conf_cols = [c for c in df.columns if c.endswith("_confidence")]
    xy_cols = [
        c
        for c in df.columns
        if c.endswith(("_x", "_y"))
        and not c.startswith(("Frame", "Person", "Participant"))
    ]

    pose_p0 = df[df["Participant"] == 1].copy()
    pose_p0["mean_conf"] = pose_p0[conf_cols].mean(axis=1)

    pose_best = (
        pose_p0.sort_values("mean_conf", ascending=False)
        .drop_duplicates(subset="Frame_Number", keep="first")
        .sort_values("Frame_Number")
        .reset_index(drop=True)
    )
    pose_best["millisec"] = pose_best["Frame_Number"] * 100

    pose_mask = pose_best[conf_cols].values > conf_threshold  # (T_p, 25) bool
    return pose_best, pose_mask, xy_cols, conf_cols


def preprocess_session(
    sensor_path: Path,
    pose_path: Path,
    out_dir: Path,
    conf_threshold: float = CONF_THRESHOLD,
) -> Path:
    """Preprocess a single session pair and save a ``.npz`` file.

    Args:
        sensor_path:    Path to the session's ``*sensors_data.txt`` file.
        pose_path:      Path to the session's ``*pose.csv`` file.
        out_dir:        Directory to write the output ``.npz`` file.
        conf_threshold: Keypoint visibility threshold forwarded to :func:`parse_pose_file`.

    Returns:
        Path to the saved ``.npz`` file.
    """
    session_id = sensor_path.parent.name  # e.g. "S1-ADL1"

    sensor_ms, sensor_features, sensor_labels, sensor_nan_mask = parse_sensor_file(
        sensor_path
    )
    pose_best, pose_mask, xy_cols, _ = parse_pose_file(pose_path, conf_threshold)

    out_path = out_dir / f"{session_id}.npz"
    np.savez(
        out_path,
        sensor_ms=sensor_ms.values.astype(np.int64),
        sensor_features=sensor_features.values.astype(np.float32),  # (T, 242)
        sensor_nan_mask=sensor_nan_mask.values,  # (T,) bool
        sensor_labels=sensor_labels.values.astype(np.int32),  # (T, 7)
        pose_ms=pose_best["millisec"].values.astype(np.int64),
        pose_xy=pose_best[xy_cols].values.astype(np.float32),  # (T_p, 50)
        pose_mask=pose_mask,  # (T_p, 25) bool
    )
    return out_path


def preprocess_all(
    raw_dir: Path,
    out_dir: Path,
    conf_threshold: float = CONF_THRESHOLD,
) -> list[Path]:
    """Preprocess every session pair found under ``raw_dir``.

    Discovers all ``*sensors_data.txt`` / ``*pose.csv`` pairs, preprocesses
    each session, writes per-session ``.npz`` files, and saves a
    ``metadata.json`` with column names and preprocessing parameters.

    Args:
        raw_dir:        Root directory containing per-session subdirectories.
        out_dir:        Directory where processed files are written.
        conf_threshold: Keypoint visibility threshold.

    Returns:
        List of paths to the written ``.npz`` files, one per session.
    """
    sensor_files = sorted(raw_dir.rglob("*sensors_data.txt"))
    pose_files = sorted(raw_dir.rglob("*pose.csv"))

    if not sensor_files:
        raise FileNotFoundError(f"No sensor files found under {raw_dir}")
    if len(sensor_files) != len(pose_files):
        raise ValueError(
            f"Found {len(sensor_files)} sensor files but {len(pose_files)} pose files "
            f"under {raw_dir} — they must match 1-to-1."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_metadata(out_dir, conf_threshold)

    out_paths: list[Path] = []
    for sf, pf in zip(sensor_files, pose_files):
        out_path = preprocess_session(sf, pf, out_dir, conf_threshold)
        out_paths.append(out_path)

    return out_paths


def _write_metadata(out_dir: Path, conf_threshold: float) -> None:
    metadata = {
        "sensor_label_cols": SENSOR_LABEL_COLS,
        "hl_activity_key": {str(k): v for k, v in HL_ACTIVITY_KEY.items()},
        "sensor_hz": SENSOR_HZ,
        "pose_fps": POSE_FPS,
        "conf_threshold": conf_threshold,
        "sensor_feature_slices": {
            "accel": [ACCEL_SLICE.start, ACCEL_SLICE.stop],
            "imu": [IMU_SLICE.start, IMU_SLICE.stop],
            "loc": [LOC_SLICE.start, LOC_SLICE.stop],
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
