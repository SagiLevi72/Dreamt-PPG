"""
PPG DREAMT Loader & Preprocessing Pipeline
-----------------------------------------

Purpose
=======
Load all PPG/BVP time series from a directory of DREAMT 64Hz files, align each sample
with a sleep-stage label, and save two persistent artifacts:
  1) RAW (stage-labeled) signals: timestamps + BVP + stage_id (no filtering)
  2) PREPROCESSED signals: bandpass-filtered + normalized BVP, aligned with labels

Key Features
============
- Robust, incremental processing: after each file is handled, both pickle artifacts
  are updated safely (temp + atomic replace), so a crash won't lose progress.
- Idempotent: if the pickle exists, already-processed files are skipped.
- Professional defaults for PPG preprocessing (Butterworth bandpass 0.5–8 Hz,
  zero-phase via filtfilt, DC removal, z-score normalization).
- Flexible sleep-stage mapping with optional inclusion of Wake/Pre-sleep.
- Clean structure, type hints, logging, and clear English-only comments.

Usage (example)
===============
python ppg_pipeline_dreamt_loader.py \
  --input-dir "C:\\Users\\sagil\\data_64Hz" \
  --out-dir   "C:\\Users\\sagil\\data_64Hz\\processed" \
  --include-wake  \
  --fs 64 --lowcut 0.5 --highcut 8.0 --order 3

Artifacts
=========
- RAW  pickle: <out-dir>/ppg_raw_labeled.pkl
- PROC pickle: <out-dir>/ppg_preprocessed.pkl

Both pickles store a dict with keys: {"version", "config", "files", "data"} where
"data" maps file_name -> {"timestamp", "bvp", "stage"} (NumPy arrays).

Notes
=====
- The loader auto-detects CSV/TSV separators and tolerates minor format variations.
- Sleep-stage mapping defaults to: N1->1, N2->2, N3->3, REM/R->4; Wake/Pre-sleep (W/P)
  are mapped to 0 if --include-wake is given, otherwise dropped.
- If timestamps are not perfectly uniform, the raw artifact preserves the original
  sample times. The preprocessing stage applies filtering on the native grid; if
  significant nonuniformity is detected, the series is resampled to a uniform grid
  at fs before filtering to ensure stable signal processing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import pickle
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal

###############################################################################
# Configuration & Constants
###############################################################################

VERSION = "1.0.0"
ALLOWED_EXT = {".csv", ".tsv", ".txt"}

# Canonical column names we expect to find; we will try to rename/fallback.
EXPECTED_COLUMNS = {
    "timestamp": ["TIMESTAMP", "time", "Time", "ts"],
    "bvp": ["BVP", "PPG", "bvp", "ppg"],
    "stage": ["Sleep_Stage", "SleepStage", "stage", "Stage"],
}

# Sleep-stage mapping policy.
# Default: map N1->1, N2->2, N3->3, REM->4. Wake/Pre-sleep mapped to 0 (if kept).
DEFAULT_STAGE_MAP = {
    "N1": 1, "N2": 2, "N3": 3,
    "R": 4, "REM": 4,
    # Wake-like labels (optional)
    "W": 0, "WAKE": 0, "P": 0, "PRE": 0,
}

###############################################################################
# Data classes
###############################################################################

@dataclass
class PreprocConfig:
    input_dir: Path
    out_dir: Path
    raw_pickle: Path
    proc_pickle: Path
    fs: float = 64.0
    lowcut: float = 0.5
    highcut: float = 8.0
    order: int = 3
    include_wake: bool = False
    resample_tol: float = 1e-4  # tolerance in seconds for sampling jitter

###############################################################################
# Utilities
###############################################################################

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def safe_pickle_dump(obj: dict, path: Path) -> None:
    """Write a pickle atomically: save to temp and then replace the target file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    shutil.move(str(tmp_path), str(path))


def load_pickle_or_init(path: Path, cfg: PreprocConfig) -> dict:
    if path.exists():
        with open(path, "rb") as f:
            obj = pickle.load(f)
        # Basic sanity injection if old pickles are missing metadata
        obj.setdefault("version", VERSION)
        obj.setdefault("config", asdict(cfg))
        obj.setdefault("files", {})
        obj.setdefault("data", {})
        return obj
    else:
        return {
            "version": VERSION,
            "created": dt.datetime.utcnow().isoformat() + "Z",
            "config": asdict(cfg),
            "files": {},  # file_name -> metadata
            "data": {},   # file_name -> {"timestamp", "bvp", "stage"}
        }


def discover_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXT:
            files.append(p)
    return sorted(files)


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to canonical names if possible; strip whitespace and normalize."""
    df = df.copy()
    rename_map = {}
    existing = {c.strip(): c for c in df.columns}
    # Try to match each expected logical column to one of the candidates
    for logical, candidates in EXPECTED_COLUMNS.items():
        for cand in candidates:
            if cand in existing:
                rename_map[existing[cand]] = logical
                break
    df.rename(columns=rename_map, inplace=True)
    return df


def read_table_auto(path: Path) -> pd.DataFrame:
    """Read CSV/TSV with separator auto-detection and safe defaults."""
    try:
        df = pd.read_csv(
            path,
            sep=None,  # auto-detect
            engine="python",
            na_filter=True,
            on_bad_lines="skip",
        )
    except Exception:
        # Fallback to tab
        df = pd.read_csv(
            path, sep="\t", engine="python", na_filter=True, on_bad_lines="skip"
        )
    return df


def map_sleep_stage(stage_val: object, include_wake: bool) -> Optional[int]:
    """Map raw stage token to integer ID. Return None if should be dropped."""
    if pd.isna(stage_val):
        return None
    s = str(stage_val).strip().upper()
    # Normalize common tokens
    token = s
    # Some datasets write full words; split if needed
    if token in {"NREM1", "NREM 1", "STAGE 1"}:
        token = "N1"
    elif token in {"NREM2", "NREM 2", "STAGE 2"}:
        token = "N2"
    elif token in {"NREM3", "NREM 3", "STAGE 3", "S3"}:
        token = "N3"
    elif token in {"REM SLEEP", "R"}:
        token = "REM"
    elif token in {"WAKE", "W", "P", "PRE", "AWAKE"}:
        token = "W"

    if token in {"W"} and not include_wake:
        return None  # drop wake/pre-sleep if policy excludes

    if token in DEFAULT_STAGE_MAP:
        mapped = DEFAULT_STAGE_MAP[token]
        # If wake is mapped to 0 but we excluded, we'd have returned None above.
        return mapped

    # Unknown token -> drop
    return None


def estimate_fs_from_timestamps(ts: np.ndarray) -> float:
    if len(ts) < 2:
        return np.nan
    diffs = np.diff(ts)
    # Use median for robustness
    med = float(np.median(diffs))
    if med <= 0:
        return np.nan
    return 1.0 / med


def needs_resample(ts: np.ndarray, target_fs: float, tol: float) -> bool:
    if len(ts) < 3:
        return False
    diffs = np.diff(ts)
    target_dt = 1.0 / target_fs
    # Check max absolute deviation from target dt
    max_dev = float(np.max(np.abs(diffs - target_dt)))
    return max_dev > tol


def resample_to_uniform(ts: np.ndarray, x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Linear resample to a uniform time grid at given fs covering [ts[0], ts[-1]]."""
    if len(ts) < 2:
        return ts, x
    t0, t1 = float(ts[0]), float(ts[-1])
    n = int(np.floor((t1 - t0) * fs)) + 1
    new_ts = t0 + np.arange(n) / fs
    # Clip to last timestamp to avoid slight extension
    new_ts = new_ts[new_ts <= t1]
    x_interp = np.interp(new_ts, ts, x)
    return new_ts, x_interp


def butter_bandpass(lowcut: float, highcut: float, fs: float, order: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    if not (0 < low < high < 1):
        raise ValueError(f"Invalid band: low={lowcut}, high={highcut}, fs={fs}")
    b, a = signal.butter(order, [low, high], btype="bandpass")
    return b, a


def preprocess_bvp(ts: np.ndarray, bvp: np.ndarray, cfg: PreprocConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Ensure uniform sampling (if needed), bandpass filter, remove DC, and z-score normalize."""
    if len(bvp) < max(8 * cfg.order, 64):
        # Too short to filter robustly; return a z-scored copy
        x = (bvp - np.nanmedian(bvp))
        std = np.nanstd(x)
        std = std if std > 0 else 1.0
        return ts, x / std

    if needs_resample(ts, cfg.fs, cfg.resample_tol):
        ts_u, bvp_u = resample_to_uniform(ts, bvp, cfg.fs)
    else:
        ts_u, bvp_u = ts, bvp

    b, a = butter_bandpass(cfg.lowcut, cfg.highcut, cfg.fs, cfg.order)
    try:
        x = signal.filtfilt(b, a, bvp_u.astype(float), method="pad")
    except Exception:
        # Fallback to detrend if filtfilt fails (e.g., due to NaNs/shortness)
        x = signal.detrend(np.nan_to_num(bvp_u, nan=np.nanmedian(bvp_u)))

    # Robust DC removal and normalization
    x = x - np.nanmedian(x)
    std = np.nanstd(x)
    std = std if std > 0 else 1.0
    x = x / std
    return ts_u, x


###############################################################################
# Core processing
###############################################################################

def process_file(path: Path, cfg: PreprocConfig, include_wake: bool) -> Tuple[Optional[dict], Optional[dict], dict]:
    """
    Read a single file and return (raw_entry, proc_entry, meta).
    raw_entry/proc_entry are dicts with keys: timestamp, bvp, stage (NumPy arrays),
    or None if the file has no usable labeled PPG samples after filtering rules.
    meta includes basic info like n_samples, fs_est, stages_present.
    """
    df = read_table_auto(path)
    df = canonicalize_columns(df)

    # Ensure required columns are present
    if not {"timestamp", "bvp", "stage"}.issubset(df.columns):
        logging.warning(f"Missing required columns in {path.name}; skipping.")
        return None, None, {"error": "missing_columns"}

    # Drop rows with missing BVP or timestamp
    df = df.dropna(subset=["timestamp", "bvp"]).copy()

    # Map stages and optionally drop wake
    stage_ids = df["stage"].apply(lambda s: map_sleep_stage(s, include_wake))
    mask = stage_ids.notna()
    if not mask.any():
        logging.info(f"No labeled samples retained in {path.name}; possibly only wake and include_wake=False.")
        return None, None, {"warning": "no_labeled_samples"}

    df = df.loc[mask].copy()
    df["stage_id"] = stage_ids.loc[mask].astype(int)

    ts = df["timestamp"].astype(float).to_numpy()
    bvp = df["bvp"].astype(float).to_numpy()
    st = df["stage_id"].astype(int).to_numpy()

    # Estimate fs and basic metadata
    fs_est = float(estimate_fs_from_timestamps(ts))
    stages_present = {int(k): int(v) for k, v in pd.Series(st).value_counts().to_dict().items()}

    # Build raw entry
    raw_entry = {
        "timestamp": ts,
        "bvp": bvp,
        "stage": st,
    }

    # Preprocess
    ts_p, bvp_p = preprocess_bvp(ts, bvp, cfg)

    # When resampling occurred, we need to realign stage labels. A simple approach is to
    # nearest-neighbor map the integer labels to the new grid.
    if len(ts_p) != len(ts):
        st_p = np.interp(ts_p, ts, st.astype(float), left=np.nan, right=np.nan)
        # Round and coerce; drop NaNs (edges) if any
        valid = ~np.isnan(st_p)
        ts_p = ts_p[valid]
        bvp_p = bvp_p[valid]
        st_p = np.rint(st_p[valid]).astype(int)
    else:
        st_p = st

    proc_entry = {
        "timestamp": ts_p,
        "bvp": bvp_p,
        "stage": st_p,
    }

    meta = {
        "file": path.name,
        "n_samples_raw": int(len(ts)),
        "n_samples_proc": int(len(ts_p)),
        "fs_est": fs_est,
        "stages_present": stages_present,
    }
    return raw_entry, proc_entry, meta


def update_artifact(artifact: dict, file_key: str, entry: dict, meta: dict, cfg: PreprocConfig) -> dict:
    artifact.setdefault("version", VERSION)
    artifact.setdefault("config", asdict(cfg))
    artifact.setdefault("files", {})
    artifact.setdefault("data", {})

    artifact["files"][file_key] = meta
    artifact["data"][file_key] = {
        "timestamp": entry["timestamp"],
        "bvp": entry["bvp"],
        "stage": entry["stage"],
    }
    return artifact


###############################################################################
# Main
###############################################################################

def main() -> None:
    setup_logging()

    parser = argparse.ArgumentParser(description="DREAMT PPG loader and preprocessing")
    parser.add_argument("--input-dir", type=Path, default=Path(r"C:\\Users\\sagil\\data_64Hz"))
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for artifacts")
    parser.add_argument("--fs", type=float, default=64.0, help="Target sampling rate (Hz)")
    parser.add_argument("--lowcut", type=float, default=0.5, help="Bandpass low cutoff (Hz)")
    parser.add_argument("--highcut", type=float, default=8.0, help="Bandpass high cutoff (Hz)")
    parser.add_argument("--order", type=int, default=3, help="Butterworth filter order")
    parser.add_argument("--include-wake", action="store_true", help="Keep Wake/Pre-sleep as stage 0")

    args = parser.parse_args()

    out_dir = args.out_dir or (args.input_dir / "processed")
    raw_pickle = out_dir / "ppg_raw_labeled.pkl"
    proc_pickle = out_dir / "ppg_preprocessed.pkl"

    cfg = PreprocConfig(
        input_dir=args.input_dir,
        out_dir=out_dir,
        raw_pickle=raw_pickle,
        proc_pickle=proc_pickle,
        fs=args.fs,
        lowcut=args.lowcut,
        highcut=args.highcut,
        order=args.order,
        include_wake=args.include_wake,
    )

    files = discover_files(cfg.input_dir)
    if not files:
        logging.error(f"No data files found under {cfg.input_dir}")
        return

    raw_art = load_pickle_or_init(cfg.raw_pickle, cfg)
    proc_art = load_pickle_or_init(cfg.proc_pickle, cfg)

    already = set(raw_art.get("data", {}).keys()) | set(proc_art.get("data", {}).keys())
    todo = [f for f in files if f.name not in already]

    logging.info(f"Discovered {len(files)} files, {len(already)} already processed, {len(todo)} to do.")

    for i, path in enumerate(todo, 1):
        logging.info(f"[{i}/{len(todo)}] Processing: {path.name}")
        try:
            raw_entry, proc_entry, meta = process_file(path, cfg, cfg.include_wake)
            if raw_entry is None or proc_entry is None:
                logging.info(f"Skipping {path.name} (no usable samples).")
                continue

            # Update and persist artifacts atomically after each file
            raw_art = update_artifact(raw_art, path.name, raw_entry, meta, cfg)
            safe_pickle_dump(raw_art, cfg.raw_pickle)

            proc_art = update_artifact(proc_art, path.name, proc_entry, meta, cfg)
            safe_pickle_dump(proc_art, cfg.proc_pickle)

        except Exception as e:
            logging.exception(f"Failed to process {path.name}: {e}")
            # Continue to the next file without stopping the pipeline
            continue

    logging.info("Done.")


if __name__ == "__main__":
    main()
