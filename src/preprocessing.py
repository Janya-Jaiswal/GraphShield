"""Leakage-free preprocessing and schema management for PaySim Fraud Detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    AMOUNT_COL,
    ARTIFACTS_DIR,
    DST_ACCOUNT_COL,
    FEATURE_SCHEMA_FILE,
    FLAGGED_FRAUD_COL,
    IDENTIFIER_COLS,
    LABEL_COL,
    NEW_BAL_DEST_COL,
    NEW_BAL_ORG_COL,
    OLD_BAL_DEST_COL,
    OLD_BAL_ORG_COL,
    PAYSIM_TYPES,
    PREPROCESSOR_FILE,
    RANDOM_SEED,
    SRC_ACCOUNT_COL,
    STEP_COL,
    TEST_RATIO,
    TRAIN_RATIO,
    TXN_TYPE_COL,
    VAL_RATIO,
)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and normalize common transaction CSV column aliases."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    alias_map = {
        "sender": SRC_ACCOUNT_COL,
        "src_account": SRC_ACCOUNT_COL,
        "receiver": DST_ACCOUNT_COL,
        "dst_account": DST_ACCOUNT_COL,
        "txn_type": TXN_TYPE_COL,
        "timestamp": STEP_COL,
        "fraud": LABEL_COL,
        "label": LABEL_COL,
    }
    rename_map: dict[str, str] = {}
    lower_lookup = {c.lower(): c for c in df.columns}
    for alias, target in alias_map.items():
        if target not in df.columns and alias in lower_lookup:
            rename_map[lower_lookup[alias]] = target
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def encode_binary_label(series: pd.Series) -> np.ndarray:
    """Encode PaySim isFraud column: 0 = Legitimate, 1 = Fraudulent."""
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0).astype(float) != 0).astype(np.int64).to_numpy()
    cleaned = series.astype(str).str.strip().str.upper()
    return cleaned.isin({"1", "1.0", "TRUE", "FRAUD", "MALICIOUS"}).astype(np.int64).to_numpy()


def engineer_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer row-level financial transaction features without cross-sample leakage."""
    out = _normalize_columns(df)

    if STEP_COL not in out.columns:
        out[STEP_COL] = 1
    out[STEP_COL] = pd.to_numeric(out[STEP_COL], errors="coerce").fillna(1.0).astype(np.float32)

    if TXN_TYPE_COL not in out.columns:
        out[TXN_TYPE_COL] = "TRANSFER"
    out[TXN_TYPE_COL] = out[TXN_TYPE_COL].astype(str).str.strip().str.upper()

    for col in [AMOUNT_COL, OLD_BAL_ORG_COL, NEW_BAL_ORG_COL, OLD_BAL_DEST_COL, NEW_BAL_DEST_COL]:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    amt = out[AMOUNT_COL].astype(np.float32)
    old_org = out[OLD_BAL_ORG_COL].astype(np.float32)
    new_org = out[NEW_BAL_ORG_COL].astype(np.float32)
    old_dst = out[OLD_BAL_DEST_COL].astype(np.float32)
    new_dst = out[NEW_BAL_DEST_COL].astype(np.float32)

    out["orig_balance_diff"] = old_org - new_org
    out["orig_balance_error"] = (new_org + amt) - old_org
    out["dest_balance_diff"] = new_dst - old_dst
    out["dest_balance_error"] = (old_dst + amt) - new_dst
    out["amount_to_orig_balance_ratio"] = amt / (np.abs(old_org) + 1.0)
    out["amount_to_dest_balance_ratio"] = amt / (np.abs(old_dst) + 1.0)
    out["is_orig_emptied"] = ((old_org > 0.0) & (new_org <= 0.0)).astype(np.float32)
    out["log_amount"] = np.log1p(np.clip(amt, 0.0, None)).astype(np.float32)
    out["hour_of_day"] = (out[STEP_COL] % 24.0).astype(np.float32)

    if DST_ACCOUNT_COL in out.columns:
        out["is_dest_merchant"] = (
            out[DST_ACCOUNT_COL].astype(str).str.strip().str.upper().str.startswith("M").astype(np.float32)
        )
    else:
        out["is_dest_merchant"] = np.float32(0.0)

    for t_name in PAYSIM_TYPES:
        out[f"type_{t_name}"] = (out[TXN_TYPE_COL] == t_name).astype(np.float32)

    return out


def load_paysim(
    sources: str | Path | Iterable[str | Path],
    sample_n: int | None = None,
    drop_duplicates: bool = True,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Load and clean one or more PaySim transaction CSV files."""
    if isinstance(sources, (str, Path)):
        p = Path(sources)
        csv_files = sorted(p.glob("*.csv")) if p.is_dir() else [p]
    else:
        csv_files = [Path(s) for s in sources]

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {sources}")

    frames: list[pd.DataFrame] = []
    for path in csv_files:
        try:
            part = pd.read_csv(path, low_memory=False, encoding="utf-8")
        except UnicodeDecodeError:
            part = pd.read_csv(path, low_memory=False, encoding="latin1")
        part = _normalize_columns(part)
        frames.append(part)

    df = pd.concat(frames, ignore_index=True)

    if LABEL_COL not in df.columns:
        raise ValueError(f"Expected '{LABEL_COL}' column in dataset.")

    df = df.dropna(subset=[LABEL_COL, AMOUNT_COL])
    if SRC_ACCOUNT_COL in df.columns and DST_ACCOUNT_COL in df.columns:
        df = df.dropna(subset=[SRC_ACCOUNT_COL, DST_ACCOUNT_COL])
        df[SRC_ACCOUNT_COL] = df[SRC_ACCOUNT_COL].astype(str).str.strip()
        df[DST_ACCOUNT_COL] = df[DST_ACCOUNT_COL].astype(str).str.strip()

    if drop_duplicates:
        dedup_cols = [
            c
            for c in [STEP_COL, TXN_TYPE_COL, AMOUNT_COL, SRC_ACCOUNT_COL, DST_ACCOUNT_COL, LABEL_COL]
            if c in df.columns
        ]
        if dedup_cols:
            df = df.drop_duplicates(subset=dedup_cols).reset_index(drop=True)

    df = engineer_transaction_features(df)
    df["_binary_label"] = encode_binary_label(df[LABEL_COL])

    if sample_n is not None and sample_n < len(df):
        df, _ = train_test_split(
            df,
            train_size=sample_n,
            stratify=df["_binary_label"],
            random_state=random_state,
        )
        df = df.reset_index(drop=True)

    return df


def split_data_leakage_free(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified, leakage-free train / validation / test partitions."""
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    y = df["_binary_label"] if "_binary_label" in df.columns else encode_binary_label(df[LABEL_COL])

    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=y,
        random_state=random_state,
    )
    y_temp = (
        temp_df["_binary_label"]
        if "_binary_label" in temp_df.columns
        else encode_binary_label(temp_df[LABEL_COL])
    )
    val_rel = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_rel,
        stratify=y_temp,
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


class TransactionPreprocessor:
    """Fits imputation and scaling exclusively on training transactions."""

    def __init__(self) -> None:
        self.feature_cols: list[str] = []
        self.feature_stats: dict[str, dict[str, float]] = {}
        self.pipeline: Pipeline | None = None

    def fit(self, train_df: pd.DataFrame) -> "TransactionPreprocessor":
        eng_df = engineer_transaction_features(train_df)
        non_feature = set(IDENTIFIER_COLS) | {LABEL_COL, "_binary_label", FLAGGED_FRAUD_COL}
        candidates = [
            c
            for c in eng_df.columns
            if c not in non_feature and pd.api.types.is_numeric_dtype(eng_df[c])
        ]

        # Drop constant (zero-variance) columns using training data only
        valid_cols: list[str] = []
        for c in candidates:
            col_vals = eng_df[c].replace([np.inf, -np.inf], np.nan).dropna()
            if len(col_vals) > 0 and float(col_vals.std()) > 0.0:
                valid_cols.append(c)

        if not valid_cols:
            raise ValueError("No non-constant numeric feature columns found.")

        self.feature_cols = valid_cols
        X_train = eng_df[self.feature_cols].replace([np.inf, -np.inf], np.nan)

        self.pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        self.pipeline.fit(X_train)

        self.feature_stats = {}
        for c in self.feature_cols:
            col_vals = X_train[c].dropna()
            self.feature_stats[c] = {
                "min": float(col_vals.min()),
                "max": float(col_vals.max()),
                "median": float(col_vals.median()),
                "mean": float(col_vals.mean()),
                "std": float(col_vals.std()),
            }
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None or not self.feature_cols:
            raise RuntimeError("TransactionPreprocessor must be fitted before calling transform().")

        df_eng = engineer_transaction_features(df)
        aligned = pd.DataFrame(index=df_eng.index)
        for c in self.feature_cols:
            if c in df_eng.columns:
                aligned[c] = pd.to_numeric(df_eng[c], errors="coerce")
            else:
                aligned[c] = np.nan

        aligned = aligned.replace([np.inf, -np.inf], np.nan)
        imputer = self.pipeline.named_steps.get("imputer")
        scaler = self.pipeline.named_steps.get("scaler")
        if (
            imputer is not None
            and scaler is not None
            and hasattr(imputer, "statistics_")
            and hasattr(scaler, "mean_")
        ):
            fill_vals = pd.Series(imputer.statistics_, index=self.feature_cols)
            X_imp = aligned.fillna(fill_vals).to_numpy(dtype=np.float64)
            scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
            X_scaled = (X_imp - scaler.mean_) / scale
        else:
            X_scaled = self.pipeline.transform(aligned)
        return np.asarray(X_scaled, dtype=np.float32)

    def save(self, artifacts_dir: Path | str = ARTIFACTS_DIR) -> tuple[Path, Path]:
        out_dir = Path(artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        prep_path = out_dir / PREPROCESSOR_FILE
        joblib.dump(self, prep_path)

        schema_path = out_dir / FEATURE_SCHEMA_FILE
        schema = {
            "feature_cols": self.feature_cols,
            "num_features": len(self.feature_cols),
            "identifier_cols": IDENTIFIER_COLS,
            "src_account_col": SRC_ACCOUNT_COL,
            "dst_account_col": DST_ACCOUNT_COL,
            "label_col": LABEL_COL,
            "label_mapping": {"0": "Legitimate", "1": "Fraudulent"},
            "feature_stats": self.feature_stats,
        }
        schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
        return prep_path, schema_path

    @classmethod
    def load(cls, artifacts_dir: Path | str = ARTIFACTS_DIR) -> "TransactionPreprocessor":
        prep_path = Path(artifacts_dir) / PREPROCESSOR_FILE
        return joblib.load(prep_path)


FlowPreprocessor = TransactionPreprocessor
