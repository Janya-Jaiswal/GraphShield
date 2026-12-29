"""End-to-end pilot verification tests for the GraphShield PaySim pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ALL_MODELS,
    EVALUATION_CSV_FILE,
    FEATURE_SCHEMA_FILE,
    GRAPH_CONTEXT_FILE,
    MODEL_ARTIFACT_FILES,
    MODEL_CONFIGS_FILE,
    PREPROCESSOR_FILE,
    SAMPLE_TRANSACTIONS_FILE,
)
from src.inference import FraudInferenceEngine
from src.pipeline import run_training_pipeline
from src.preprocessing import load_paysim


def _make_synthetic_paysim_csv(path: Path, n_rows: int = 500) -> Path:
    rng = np.random.default_rng(42)
    known_accounts = [f"C{1000 + i}" for i in range(25)] + [f"M{9000 + i}" for i in range(10)]

    is_fraud = rng.random(n_rows) < 0.25
    txn_types = np.where(
        is_fraud,
        rng.choice(["TRANSFER", "CASH_OUT"], size=n_rows),
        rng.choice(["PAYMENT", "CASH_IN", "TRANSFER", "CASH_OUT", "DEBIT"], size=n_rows),
    )

    amounts = np.where(
        is_fraud,
        rng.uniform(40000.0, 200000.0, size=n_rows),
        rng.uniform(100.0, 15000.0, size=n_rows),
    )
    old_org = np.where(is_fraud, amounts, amounts + rng.uniform(500.0, 50000.0, size=n_rows))
    new_org = np.where(is_fraud, 0.0, old_org - amounts)
    old_dst = rng.uniform(0.0, 30000.0, size=n_rows)
    new_dst = np.where(is_fraud, old_dst, old_dst + amounts)

    df = pd.DataFrame(
        {
            "step": rng.integers(1, 200, size=n_rows),
            "type": txn_types,
            "amount": amounts,
            "nameOrig": rng.choice(known_accounts[:25], size=n_rows),
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org,
            "nameDest": rng.choice(known_accounts, size=n_rows),
            "oldbalanceDest": old_dst,
            "newbalanceDest": new_dst,
            "isFraud": is_fraud.astype(int),
            "isFlaggedFraud": np.zeros(n_rows, dtype=int),
        }
    )
    csv_path = path / "synthetic_paysim.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def test_full_pilot_pipeline_and_unseen_account_inference(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    _make_synthetic_paysim_csv(data_dir, n_rows=500)

    df = load_paysim(data_dir, drop_duplicates=True)
    assert len(df) >= 490
    assert "_binary_label" in df.columns

    eval_df = run_training_pipeline(
        df,
        artifacts_dir=artifacts_dir,
        force_retrain=True,
        ml_optuna_trials=2,
        gnn_optuna_trials=2,
        gnn_epochs=6,
        gnn_patience=3,
        optuna_timeout=60,
    )

    assert len(eval_df) == 6
    assert set(eval_df["model_key"]) == set(ALL_MODELS)
    assert int(eval_df["tuned"].sum()) == 4  # Top 2 ML + Top 2 GNN

    for m in ALL_MODELS:
        assert (artifacts_dir / MODEL_ARTIFACT_FILES[m]).exists()
    for fname in [
        PREPROCESSOR_FILE,
        FEATURE_SCHEMA_FILE,
        MODEL_CONFIGS_FILE,
        GRAPH_CONTEXT_FILE,
        EVALUATION_CSV_FILE,
        SAMPLE_TRANSACTIONS_FILE,
    ]:
        assert (artifacts_dir / fname).exists()

    schema = json.loads((artifacts_dir / FEATURE_SCHEMA_FILE).read_text(encoding="utf-8"))
    assert schema["num_features"] >= 15

    # Verify cached skip behavior when force_retrain=False
    eval_df_cached = run_training_pipeline(
        df,
        artifacts_dir=artifacts_dir,
        force_retrain=False,
        ml_optuna_trials=1,
        gnn_optuna_trials=1,
        gnn_epochs=4,
        gnn_patience=2,
        optuna_timeout=30,
    )
    assert len(eval_df_cached) == 6

    # Verify Streamlit inference engine + unseen account handling
    engine = FraudInferenceEngine(artifacts_dir)
    assert engine.is_ready()
    assert set(engine.available_models) == set(ALL_MODELS)

    unseen_txn = pd.DataFrame(
        [
            {
                "step": 100,
                "type": "TRANSFER",
                "amount": 95000.0,
                "nameOrig": "C_UNSEEN_1",
                "oldbalanceOrg": 95000.0,
                "newbalanceOrig": 0.0,
                "nameDest": "C_UNSEEN_2",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
            }
        ]
    )
    comp = engine.compare_all(unseen_txn)
    assert len(comp) == 6
    for out in comp:
        prob = float(out["probabilities"][0])
        assert 0.0 <= prob <= 1.0
        if out["model_key"] in ("gcn", "graphsage", "gat"):
            assert bool(out["unseen_src_mask"][0]) is True
            assert bool(out["unseen_dst_mask"][0]) is True
