"""Central configuration, model registry, and artifact paths for GraphShield (PaySim Fraud Detection)."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(os.environ.get("GRAPHSHIELD_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
DATA_DIR = Path(os.environ.get("GRAPHSHIELD_DATA_DIR", PROJECT_ROOT / "data"))

RANDOM_SEED = 42

ML_MODELS = [
    "logistic_regression",
    "random_forest",
    "xgboost",
]

GNN_MODELS = [
    "gcn",
    "graphsage",
    "gat",
]

ALL_MODELS = ML_MODELS + GNN_MODELS

MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "gcn": "Graph Convolutional Network (GCN)",
    "graphsage": "GraphSAGE",
    "gat": "Graph Attention Network (GAT)",
}

MODEL_FAMILY = {
    "logistic_regression": "Traditional ML",
    "random_forest": "Traditional ML",
    "xgboost": "Traditional ML",
    "gcn": "GNN",
    "graphsage": "GNN",
    "gat": "GNN",
}

MODEL_ARTIFACT_FILES = {
    "logistic_regression": "logistic_regression.joblib",
    "random_forest": "random_forest.joblib",
    "xgboost": "xgboost.json",
    "gcn": "gcn.pt",
    "graphsage": "graphsage.pt",
    "gat": "gat.pt",
}

PREPROCESSOR_FILE = "preprocessor.joblib"
FEATURE_SCHEMA_FILE = "feature_schema.json"
MODEL_CONFIGS_FILE = "model_configs.json"
GRAPH_CONTEXT_FILE = "graph_context.pt"
EVALUATION_CSV_FILE = "evaluation_results.csv"
SAMPLE_TRANSACTIONS_FILE = "sample_transactions.csv"

# PaySim non-feature identifier / label columns
STEP_COL = "step"
TXN_TYPE_COL = "type"
AMOUNT_COL = "amount"
SRC_ACCOUNT_COL = "nameOrig"
DST_ACCOUNT_COL = "nameDest"
OLD_BAL_ORG_COL = "oldbalanceOrg"
NEW_BAL_ORG_COL = "newbalanceOrig"
OLD_BAL_DEST_COL = "oldbalanceDest"
NEW_BAL_DEST_COL = "newbalanceDest"
LABEL_COL = "isFraud"
FLAGGED_FRAUD_COL = "isFlaggedFraud"

IDENTIFIER_COLS = [
    SRC_ACCOUNT_COL,
    DST_ACCOUNT_COL,
    TXN_TYPE_COL,
    FLAGGED_FRAUD_COL,
]

PAYSIM_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

# Default split proportions (train / val / test)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
