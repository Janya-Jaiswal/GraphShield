"""GraphShield — Clean Streamlit app comparing all 6 PaySim Fraud Detection models."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    ALL_MODELS,
    AMOUNT_COL,
    ARTIFACTS_DIR,
    DST_ACCOUNT_COL,
    EVALUATION_CSV_FILE,
    GNN_MODELS,
    LABEL_COL,
    MODEL_DISPLAY_NAMES,
    MODEL_FAMILY,
    SAMPLE_TRANSACTIONS_FILE,
    SRC_ACCOUNT_COL,
    STEP_COL,
    TXN_TYPE_COL,
)
from src.inference import FraudInferenceEngine

st.set_page_config(
    page_title="GraphShield | PaySim Fraud Detection",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 16px;
        color: #111827;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

HISTORY_FILE = ARTIFACTS_DIR / "prediction_history.csv"


@st.cache_resource
def get_engine(artifacts_dir: str) -> FraudInferenceEngine:
    return FraudInferenceEngine(artifacts_dir)


def _decode_true_label(val: object) -> tuple[int, str]:
    s = str(val).strip().upper()
    if s in ("0", "0.0", "LEGITIMATE", "BENIGN", "NORMAL"):
        return 0, "Legitimate (0)"
    return 1, "Fraudulent (1)"


def load_history() -> pd.DataFrame:
    if "pred_history" in st.session_state:
        return st.session_state["pred_history"]
    if HISTORY_FILE.exists():
        df = pd.read_csv(HISTORY_FILE)
    else:
        df = pd.DataFrame(
            columns=[
                "timestamp",
                "sender_account",
                "receiver_account",
                "type",
                "amount",
                "consensus_prediction",
                "fraud_votes",
                "avg_fraud_prob",
                "real_label",
                "unseen_account",
            ]
        )
    st.session_state["pred_history"] = df
    return df


def append_history(rows: list[dict]) -> None:
    if not rows:
        return
    hist = load_history()
    new_df = pd.concat([pd.DataFrame(rows), hist], ignore_index=True).head(500)
    st.session_state["pred_history"] = new_df
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    new_df.to_csv(HISTORY_FILE, index=False)


def build_account_graph_figure(
    df: pd.DataFrame,
    probs: np.ndarray,
    preds: np.ndarray,
    unseen_src: np.ndarray,
    unseen_dst: np.ndarray,
) -> go.Figure:
    """Interactive white-background Plotly network graph of accounts and predicted transactions."""
    G = nx.DiGraph()
    max_edges = min(len(df), 120)

    for i in range(max_edges):
        src = str(df.iloc[i].get(SRC_ACCOUNT_COL, f"src_{i}"))
        dst = str(df.iloc[i].get(DST_ACCOUNT_COL, f"dst_{i}"))
        G.add_node(src, unseen=bool(unseen_src[i]))
        G.add_node(dst, unseen=bool(unseen_dst[i]))
        G.add_edge(src, dst, prob=float(probs[i]), pred=int(preds[i]))

    pos = nx.spring_layout(G, seed=42, k=0.75)

    legit_x, legit_y = [], []
    fraud_x, fraud_y = [], []
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if data["pred"] == 1:
            fraud_x.extend([x0, x1, None])
            fraud_y.extend([y0, y1, None])
        else:
            legit_x.extend([x0, x1, None])
            legit_y.extend([y0, y1, None])

    fig = go.Figure()
    if legit_x:
        fig.add_trace(
            go.Scatter(
                x=legit_x,
                y=legit_y,
                mode="lines",
                line={"width": 2.2, "color": "#16A34A"},
                name="Legitimate Txn (0)",
                hoverinfo="none",
            )
        )
    if fraud_x:
        fig.add_trace(
            go.Scatter(
                x=fraud_x,
                y=fraud_y,
                mode="lines",
                line={"width": 3.0, "color": "#DC2626"},
                name="Fraudulent Txn (1)",
                hoverinfo="none",
            )
        )

    known_x, known_y, known_txt = [], [], []
    unseen_x, unseen_y, unseen_txt = [], [], []
    for node, data in G.nodes(data=True):
        x, y = pos[node]
        deg = G.degree(node)
        status = "Unseen (Cold-Start)" if data.get("unseen") else "Known Historical"
        label = f"Account: {node}<br>Connections: {deg}<br>Status: {status}"
        if data.get("unseen"):
            unseen_x.append(x)
            unseen_y.append(y)
            unseen_txt.append(label)
        else:
            known_x.append(x)
            known_y.append(y)
            known_txt.append(label)

    if known_x:
        fig.add_trace(
            go.Scatter(
                x=known_x,
                y=known_y,
                mode="markers+text",
                marker={"size": 16, "color": "#0284C7", "symbol": "circle"},
                text=[n for n, d in G.nodes(data=True) if not d.get("unseen")],
                textposition="top center",
                hovertext=known_txt,
                hoverinfo="text",
                name="Known Account",
            )
        )
    if unseen_x:
        fig.add_trace(
            go.Scatter(
                x=unseen_x,
                y=unseen_y,
                mode="markers+text",
                marker={"size": 18, "color": "#D97706", "symbol": "diamond"},
                text=[n for n, d in G.nodes(data=True) if d.get("unseen")],
                textposition="top center",
                hovertext=unseen_txt,
                hoverinfo="text",
                name="Unseen Account",
            )
        )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": "#111827"},
        title="Account & Transaction Connection Graph",
        showlegend=True,
        hovermode="closest",
        margin={"l": 15, "r": 15, "t": 45, "b": 15},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        height=420,
    )
    return fig


def main() -> None:
    st.title("GraphShield — Financial Fraud Detection")
    st.caption("Comparing 3 Traditional ML Models + 3 Edge-Aware GNNs (GCN, GraphSAGE, GAT)")

    with st.sidebar:
        st.header("Loaded Models")
        artifacts_input = st.text_input("Artifacts Folder", value=str(ARTIFACTS_DIR))
        engine = get_engine(artifacts_input)
        available = engine.available_models

        if not engine.is_ready():
            st.error(
                "No trained models found in `artifacts/`. "
                "Place your Colab-trained `artifacts/` folder there."
            )
            st.stop()

        st.progress(
            len(available) / len(ALL_MODELS),
            text=f"{len(available)}/{len(ALL_MODELS)} models trained ({len(available) / len(ALL_MODELS):.0%})",
        )
        for m in ALL_MODELS:
            status = "Loaded" if m in available else "Missing"
            st.write(f"- {MODEL_DISPLAY_NAMES[m]} ({status})")

    tab_main, tab_eval, tab_history = st.tabs(
        [
            "Dataset & Prediction",
            "Evaluation & Power BI",
            "History",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Sample Table + Editable Transaction + All-6-Model Compare
    # ------------------------------------------------------------------
    with tab_main:
        st.info("To see how data exploration (EDA) and preprocessing/training work, open the Colab notebooks below:")
        nb_c1, nb_c2 = st.columns(2)
        nb_c1.link_button(
            "Open EDA Notebook in Colab",
            "https://colab.research.google.com/drive/1PF5x8KFaaqO3sys-QeNmxMvXMQcn8YRI",
            width="stretch",
        )
        nb_c2.link_button(
            "Open Preprocessing & Training Notebook in Colab",
            "https://colab.research.google.com/drive/168uxRcOAJI8uNT-bwI_7_vPZX-KG1HfA",
            width="stretch",
        )

        sample_path = Path(artifacts_input) / SAMPLE_TRANSACTIONS_FILE
        feature_cols = engine.feature_schema.get("feature_cols", [])

        if sample_path.exists():
            sample_df = pd.read_csv(sample_path)
            st.subheader("1. Sample Records from PaySim Test Set")

            preview_cols = [
                c
                for c in [
                    STEP_COL,
                    TXN_TYPE_COL,
                    AMOUNT_COL,
                    SRC_ACCOUNT_COL,
                    "oldbalanceOrg",
                    "newbalanceOrig",
                    DST_ACCOUNT_COL,
                    "oldbalanceDest",
                    "newbalanceDest",
                    LABEL_COL,
                ]
                if c in sample_df.columns
            ]
            st.dataframe(
                sample_df[preview_cols] if preview_cols else sample_df.head(20),
                width="stretch",
                height=240,
            )

            row_idx = st.number_input(
                "Pick a row index to inspect, edit, and predict",
                min_value=0,
                max_value=max(len(sample_df) - 1, 0),
                value=0,
            )
            base_row = sample_df.iloc[int(row_idx)].to_dict()
        else:
            st.info(f"No `{SAMPLE_TRANSACTIONS_FILE}` found; using default transaction values.")
            base_row = {
                STEP_COL: 1,
                TXN_TYPE_COL: "TRANSFER",
                AMOUNT_COL: 50000.0,
                SRC_ACCOUNT_COL: "C100001",
                "oldbalanceOrg": 50000.0,
                "newbalanceOrig": 0.0,
                DST_ACCOUNT_COL: "C200002",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 50000.0,
            }

        has_real_label = LABEL_COL in base_row and pd.notna(base_row[LABEL_COL])
        true_int, true_text = (
            _decode_true_label(base_row[LABEL_COL]) if has_real_label else (None, "Unknown")
        )

        st.subheader("2. Edit Transaction Values (Optional)")
        key_cols = [
            c
            for c in [
                SRC_ACCOUNT_COL,
                DST_ACCOUNT_COL,
                TXN_TYPE_COL,
                STEP_COL,
                AMOUNT_COL,
                "oldbalanceOrg",
                "newbalanceOrig",
                "oldbalanceDest",
                "newbalanceDest",
            ]
            if c in base_row or c in (SRC_ACCOUNT_COL, DST_ACCOUNT_COL, TXN_TYPE_COL, AMOUNT_COL)
        ]
        quick_df = pd.DataFrame([{c: base_row.get(c, 0.0) for c in key_cols}])
        edited_quick = st.data_editor(quick_df, width="stretch", num_rows="fixed")

        full_row = dict(base_row)
        for c in key_cols:
            full_row[c] = edited_quick.iloc[0][c]

        with st.expander(f"Edit All {len(feature_cols)} Engineered Features"):
            cols = st.columns(4)
            for idx, feat in enumerate(feature_cols):
                if feat in key_cols:
                    continue
                full_row[feat] = cols[idx % 4].number_input(
                    feat,
                    value=float(full_row.get(feat, 0.0)),
                    format="%.4f",
                    key=f"edit_{row_idx if sample_path.exists() else 0}_{feat}",
                )

        input_df = pd.DataFrame([full_row])

        if st.button("Predict & Compare All 6 Models", type="primary", width="stretch"):
            comp_outputs = engine.compare_all(input_df)
            comp_rows = []
            for o in comp_outputs:
                p = float(o["probabilities"][0])
                c = int(o["predictions"][0])
                comp_rows.append(
                    {
                        "Model": o["model_name"],
                        "Family": MODEL_FAMILY[o["model_key"]],
                        "Prediction": "Fraudulent (1)" if c == 1 else "Legitimate (0)",
                        "Fraud Probability": p,
                        "Matches Real Answer": (
                            "Yes" if (true_int is not None and c == true_int) else
                            ("No" if true_int is not None else "N/A")
                        ),
                        "Latency (ms)": round(o["latency_ms"], 2),
                    }
                )
            comp_df = pd.DataFrame(comp_rows)

            fraud_votes = sum(int(o["predictions"][0]) for o in comp_outputs)
            consensus = 1 if fraud_votes >= (len(comp_outputs) / 2) else 0
            consensus_text = "Fraudulent (1)" if consensus == 1 else "Legitimate (0)"
            avg_prob = float(np.mean([float(o["probabilities"][0]) for o in comp_outputs]))

            gnn_out = next((o for o in comp_outputs if o["model_key"] in GNN_MODELS), comp_outputs[0])
            unseen = bool(gnn_out["unseen_src_mask"][0] or gnn_out["unseen_dst_mask"][0])

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Consensus Prediction", consensus_text, f"{fraud_votes}/{len(comp_outputs)} Fraud votes")
            m2.metric("Avg Fraud Probability", f"{avg_prob:.2%}")
            if true_int is not None:
                match_str = "Match" if consensus == true_int else "Mismatch"
                m3.metric("Real Dataset Answer", true_text, delta=match_str)
            else:
                m3.metric("Real Dataset Answer", "N/A (Custom)")
            m4.metric("Account Context", "Unseen Account" if unseen else "Known Account")

            st.dataframe(comp_df, width="stretch")

            append_history(
                [
                    {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "sender_account": str(full_row.get(SRC_ACCOUNT_COL, "N/A")),
                        "receiver_account": str(full_row.get(DST_ACCOUNT_COL, "N/A")),
                        "type": str(full_row.get(TXN_TYPE_COL, "N/A")),
                        "amount": float(full_row.get(AMOUNT_COL, 0.0)),
                        "consensus_prediction": "Fraudulent" if consensus == 1 else "Legitimate",
                        "fraud_votes": f"{fraud_votes}/{len(comp_outputs)}",
                        "avg_fraud_prob": round(avg_prob, 4),
                        "real_label": true_text,
                        "unseen_account": unseen,
                    }
                ]
            )

            col_v1, col_v2 = st.columns(2)
            with col_v1:
                fig_bar = px.bar(
                    comp_df,
                    x="Fraud Probability",
                    y="Model",
                    color="Family",
                    orientation="h",
                    range_x=[0, 1],
                    text_auto=".2%",
                    template="plotly_white",
                    color_discrete_map={"Traditional ML": "#2563EB", "GNN": "#EA580C"},
                    title="Fraud Probability Across All 6 Models",
                )
                fig_bar.update_layout(
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    font={"color": "#111827"},
                    height=420,
                    margin={"l": 15, "r": 15, "t": 45, "b": 15},
                )
                st.plotly_chart(fig_bar, width="stretch")

            with col_v2:
                fig_graph = build_account_graph_figure(
                    input_df,
                    gnn_out["probabilities"],
                    gnn_out["predictions"],
                    gnn_out["unseen_src_mask"],
                    gnn_out["unseen_dst_mask"],
                )
                st.plotly_chart(fig_graph, width="stretch")

    # ------------------------------------------------------------------
    # TAB 2: Evaluation & Power BI
    # ------------------------------------------------------------------
    with tab_eval:
        st.subheader("Model Evaluation & Power BI Summary")
        eval_path = Path(artifacts_input) / EVALUATION_CSV_FILE

        drive_preview_url = "https://drive.google.com/file/d/1fMkagVkGnWh6ZAXqRygjydGgaxXqh2EK/preview"
        drive_view_url = "https://drive.google.com/file/d/1fMkagVkGnWh6ZAXqRygjydGgaxXqh2EK/view?usp=sharing"
        st.link_button("Open Power BI Report in Google Drive", drive_view_url)
        st.iframe(drive_preview_url, height=720)

        if eval_path.exists():
            eval_df = pd.read_csv(eval_path)
            best_f1_row = eval_df.loc[eval_df["f1_score"].idxmax()]
            best_pr_row = eval_df.loc[eval_df["pr_auc"].idxmax()]
            fastest_row = eval_df.loc[eval_df["inference_latency_ms_per_sample"].idxmin()]
            smallest_row = eval_df.loc[eval_df["model_size_kb"].idxmin()]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Best F1-Score", f"{best_f1_row['f1_score']:.4f}", best_f1_row["model_name"])
            k2.metric("Best PR-AUC", f"{best_pr_row['pr_auc']:.4f}", best_pr_row["model_name"])
            k3.metric(
                "Fastest Inference",
                f"{fastest_row['inference_latency_ms_per_sample']:.4f} ms/txn",
                fastest_row["model_name"],
            )
            k4.metric("Smallest Model", f"{smallest_row['model_size_kb']:.1f} KB", smallest_row["model_name"])

            melt_df = eval_df.melt(
                id_vars=["model_name", "model_family"],
                value_vars=["precision", "recall", "f1_score", "pr_auc"],
                var_name="Metric",
                value_name="Score",
            )
            fig_eval = px.bar(
                melt_df,
                x="model_name",
                y="Score",
                color="Metric",
                barmode="group",
                template="plotly_white",
                title="Precision, Recall, F1-Score & PR-AUC Across All 6 Models",
            )
            st.plotly_chart(fig_eval, width="stretch")

            with st.expander("View Raw Evaluation Metrics Table"):
                st.dataframe(eval_df, width="stretch")

            history_rows = []
            for gnn_key in GNN_MODELS:
                for h in engine.model_configs.get(gnn_key, {}).get("history", []):
                    history_rows.append(
                        {
                            "Model": MODEL_DISPLAY_NAMES[gnn_key],
                            "Epoch": int(h["epoch"]),
                            "Train Loss": float(h["train_loss"]),
                            "Val Score (0.5*F1 + 0.5*PR-AUC)": float(h["val_score"]),
                        }
                    )
            if history_rows:
                hist_df_plot = pd.DataFrame(history_rows)
                c_l1, c_l2 = st.columns(2)
                with c_l1:
                    st.plotly_chart(
                        px.line(
                            hist_df_plot,
                            x="Epoch",
                            y="Train Loss",
                            color="Model",
                            markers=True,
                            template="plotly_white",
                            title="GNN Training Loss per Epoch",
                        ),
                        width="stretch",
                    )
                with c_l2:
                    st.plotly_chart(
                        px.line(
                            hist_df_plot,
                            x="Epoch",
                            y="Val Score (0.5*F1 + 0.5*PR-AUC)",
                            color="Model",
                            markers=True,
                            template="plotly_white",
                            title="GNN Validation Score per Epoch",
                        ),
                        width="stretch",
                    )
        else:
            st.info(f"No `{EVALUATION_CSV_FILE}` found in `{artifacts_input}` yet.")

    # ------------------------------------------------------------------
    # TAB 3: Prediction History
    # ------------------------------------------------------------------
    with tab_history:
        st.subheader("Prediction History")
        hist_df = load_history()
        if hist_df.empty:
            st.info("No predictions recorded yet.")
        else:
            st.dataframe(hist_df, width="stretch")
            if st.button("Clear History"):
                st.session_state["pred_history"] = hist_df.iloc[0:0]
                if HISTORY_FILE.exists():
                    HISTORY_FILE.unlink()
                st.rerun()


if __name__ == "__main__":
    main()
