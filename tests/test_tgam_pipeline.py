"""Automated Test Suite for TGAM AI Emotion Recognition Pipeline."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.ai.inference_pipeline import InferencePipeline
from backend.ai.model_loader import ModelLoader
from backend.collection.emotion_labeling import NEGATIVE, NEUTRAL, POSITIVE, is_binary_trainable_label, parse_label
from backend.config import SystemSettings
from backend.features.feature_extraction import FEATURE_COLUMNS, extract_features
from backend.main import app
from backend.processing.artifact_detection import ArtifactDetector
from backend.processing.noise_filter import EEGNoiseFilter, FilterConfig
from backend.processing.signal_quality import assess_signal_quality
from backend.sensor.thinkgear_parser import ThinkGearParser
from training.iterative_trainer import train_until_accuracy_drops
from training.train import train_and_export


def _build_thinkgear_frame(payload: bytes) -> bytes:
    chksum = (~sum(payload)) & 0xFF
    return bytes([0xAA, 0xAA, len(payload)]) + payload + bytes([chksum])


def test_thinkgear_parser_decodes_raw_poor_signal_and_bands():
    parser = ThinkGearParser()
    raw_val = -245
    bands = [100, 200, 300, 400, 500, 600, 700, 800]
    band_bytes = b"".join(v.to_bytes(3, "big") for v in bands)

    payload = (
        bytes([0x02, 0])  # Poor signal = 0
        + bytes([0x04, 75])  # Attention = 75
        + bytes([0x05, 60])  # Meditation = 60
        + bytes([0x80, 2]) + struct.pack(">h", raw_val)
        + bytes([0x83, 24]) + band_bytes
    )
    frame = _build_thinkgear_frame(payload)
    # Feed in split chunks to test streaming reassembly
    pkts1 = parser.feed(frame[:5], arrival_ts=1000.0)
    pkts2 = parser.feed(frame[5:], arrival_ts=1000.1)

    assert pkts1 == []
    assert len(pkts2) == 1
    pkt = pkts2[0]
    assert pkt.poor_signal == 0
    assert pkt.attention == 75
    assert pkt.meditation == 60
    assert pkt.raw_eeg == raw_val
    assert pkt.eeg_bands is not None
    assert pkt.eeg_bands["delta"] == 100
    assert pkt.eeg_bands["mid_gamma"] == 800


def test_thinkgear_parser_rejects_bad_checksum():
    parser = ThinkGearParser()
    bad_frame = bytes([0xAA, 0xAA, 2, 0x02, 0x00, 0x00])  # wrong checksum
    pkts = parser.feed(bad_frame)
    assert pkts == []
    assert parser.checksum_errors == 1


def test_causal_noise_filter_attenuates_50hz_and_dc():
    fs = 512.0
    t = np.arange(int(fs * 4)) / fs
    # 10 Hz alpha + 50 Hz powerline noise + DC offset
    alpha = 40.0 * np.sin(2 * np.pi * 10.0 * t)
    hum_50hz = 100.0 * np.sin(2 * np.pi * 50.0 * t)
    raw = alpha + hum_50hz + 500.0

    flt = EEGNoiseFilter(FilterConfig(sampling_rate=fs))
    clean = flt.filter_causal(raw)

    # Check steady-state tail: DC removed and 50 Hz strongly attenuated
    tail = clean[int(fs):]
    assert abs(np.mean(tail)) < 5.0
    assert np.std(tail) < np.std(raw) * 0.6


def test_artifact_and_signal_quality_detection():
    detector = ArtifactDetector(amplitude_threshold=1500.0, poor_signal_threshold=50)
    fs = 512.0
    t = np.arange(int(fs * 2)) / fs
    clean = 30.0 * np.sin(2 * np.pi * 10.0 * t)
    poor_ok = np.zeros_like(clean)
    sq_good = assess_signal_quality(clean, raw_eeg=clean, poor_signal_values=poor_ok, detector=detector)
    assert sq_good.is_usable is True
    assert sq_good.status == "GOOD"

    flat = np.zeros_like(clean)
    sq_bad = assess_signal_quality(flat, raw_eeg=flat, poor_signal_values=np.full_like(flat, 200), detector=detector)
    assert sq_bad.is_usable is False
    assert sq_bad.status == "INVALID"


def test_labeling_rules():
    assert parse_label("positive") == POSITIVE
    assert parse_label("Happy") == POSITIVE
    assert parse_label("Stressed") == NEGATIVE
    assert parse_label("neutral") == NEUTRAL
    assert is_binary_trainable_label(POSITIVE) is True
    assert is_binary_trainable_label(NEUTRAL) is False


def test_cross_subject_training_export_and_inference(tmp_path: Path):
    # Create synthetic multi-subject feature dataset to test LOSO CV, export, load, and reject option
    rng = np.random.default_rng(42)
    fs = 512.0
    t = np.arange(int(fs * 4)) / fs
    rows = []
    for pid_idx in range(1, 5):
        pid = f"P00{pid_idx}"
        for label in (NEGATIVE, POSITIVE):
            for w in range(6):
                freq = 10.0 if label == POSITIVE else 22.0
                sig = 40.0 * np.sin(2 * np.pi * freq * t) + rng.normal(0, 5.0, size=t.size)
                feats = extract_features(sig, sampling_rate=fs)
                rows.append({"participant_id": pid, "emotion_label": label, **feats})

    csv_path = tmp_path / "eeg_features.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    models_dir = tmp_path / "trained_models"
    settings = SystemSettings(confidence_threshold=0.60)
    res = train_and_export(
        dataset_csv=csv_path,
        model_names=["logistic_regression", "random_forest"],
        output_dir=models_dir,
        settings=settings,
    )
    assert res["evaluation_report"]["cv_strategy"] == "Leave-One-Subject-Out (LOSO)"
    assert res["evaluation_report"]["num_participants"] == 4
    assert (models_dir / "emotion_model.pkl").exists()
    assert (models_dir / "scaler.pkl").exists()

    loader = ModelLoader(models_dir=models_dir)
    bundle = loader.load()
    assert bundle is not None
    assert bundle.feature_columns == FEATURE_COLUMNS

    pipeline = InferencePipeline(bundle, settings)
    test_sig = 40.0 * np.sin(2 * np.pi * 10.0 * t)
    out = pipeline.predict_window(
        filtered_eeg=test_sig,
        raw_eeg=test_sig,
        poor_signal_values=np.zeros_like(test_sig),
        sampling_rate=fs,
        participant_id="NEW_TEST",
    )
    assert out["prediction"] in ("POSITIVE", "NEGATIVE", "UNCERTAIN")
    assert out["signal_quality"] == "GOOD"


def test_single_train_single_test_holdout(tmp_path: Path):
    rng = np.random.default_rng(7)
    fs = 512.0
    t = np.arange(int(fs * 4)) / fs
    rows = []
    for pid in ("P001", "P002"):
        for label in (NEGATIVE, POSITIVE):
            for _ in range(8):
                freq = 10.0 if label == POSITIVE else 24.0
                sig = 35.0 * np.sin(2 * np.pi * freq * t) + rng.normal(0, 4.0, size=t.size)
                feats = extract_features(sig, sampling_rate=fs)
                rows.append({"participant_id": pid, "emotion_label": label, **feats})

    csv_path = tmp_path / "eeg_features_1v1.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    res = train_and_export(
        dataset_csv=csv_path,
        model_names=["logistic_regression"],
        output_dir=tmp_path / "models",
        train_participants=["P001"],
        test_participants=["P002"],
    )
    rep = res["evaluation_report"]
    assert rep["participants"] == ["P001"]
    assert rep["holdout_test_participants"] == ["P002"]
    assert "holdout_test_metrics" in rep


def test_iterative_trainer_stops_and_exports_best(tmp_path: Path):
    rng = np.random.default_rng(12)
    fs = 512.0
    t = np.arange(int(fs * 4)) / fs
    rows = []
    for pid in ("P001", "P002"):
        for label in (NEGATIVE, POSITIVE):
            for _ in range(10):
                freq = 10.0 if label == POSITIVE else 25.0
                sig = 30.0 * np.sin(2 * np.pi * freq * t) + rng.normal(0, 6.0, size=t.size)
                feats = extract_features(sig, sampling_rate=fs)
                rows.append({"participant_id": pid, "emotion_label": label, **feats})

    csv_path = tmp_path / "eeg_iter.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    res = train_until_accuracy_drops(
        dataset_csv=csv_path,
        algorithm="mlp",
        max_iterations=15,
        min_iterations=3,
        patience=1,
        output_dir=tmp_path / "iter_models",
        train_participants=["P001"],
        test_participants=["P002"],
    )
    assert res["best_iteration"] >= 1
    assert len(res["evaluation_report"]["accuracy_history"]) >= 3
    assert (tmp_path / "iter_models" / "emotion_model.pkl").exists()


def test_fastapi_endpoints_smoke():
    client = TestClient(app)
    r_sys = client.get("/api/system/status")
    assert r_sys.status_code == 200
    assert "cpu_percent" in r_sys.json()

    r_ports = client.get("/api/sensor/ports")
    assert r_ports.status_code == 200
    assert "ports" in r_ports.json()

    r_set = client.get("/api/settings")
    assert r_set.status_code == 200
    assert "settings" in r_set.json()
