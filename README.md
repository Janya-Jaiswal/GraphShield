# GraphShield — Financial Fraud Detection on PaySim

**GraphShield** is an end-to-end financial fraud detection system that trains, tunes, benchmarks, and serves **six models**—**three Traditional Machine Learning** models and **three Edge-Aware Graph Neural Networks (GNNs)**—for binary transaction classification (`0 = Legitimate`, `1 = Fraudulent`) on the **PaySim** dataset (**6,362,620** transactions; **954,393** untouched test transactions).

### Direct Links
- **EDA Notebook (Google Colab):** [Open EDA Notebook in Colab](https://colab.research.google.com/drive/1PF5x8KFaaqO3sys-QeNmxMvXMQcn8YRI)
- **Preprocessing & Training Notebook (Google Colab):** [Open Training Notebook in Colab](https://colab.research.google.com/drive/168uxRcOAJI8uNT-bwI_7_vPZX-KG1HfA)
- **Power BI Fraud Report PDF (Google Drive):** [Open Power BI Report in Google Drive](https://drive.google.com/file/d/1fMkagVkGnWh6ZAXqRygjydGgaxXqh2EK/view?usp=sharing)

---

## Table of Contents

1. [System Architecture & Colab–Drive–Local Workflow](#1-system-architecture--colabdrivelocal-workflow)
2. [Why There Are Two Preprocessing Files (`.ipynb` vs `.py`)](#2-why-there-are-two-preprocessing-files-ipynb-vs-py)
3. [Models Implemented](#3-models-implemented)
4. [Leakage-Free Data Engineering & Dataset EDA](#4-leakage-free-data-engineering--dataset-eda)
5. [Account-Transaction Graph Construction & Unseen-Account Handling](#5-account-transaction-graph-construction--unseen-account-handling)
6. [Training, Shortlisting & Optuna Strategy](#6-training-shortlisting--optuna-strategy)
7. [Experimental Results (954,393 Untouched Test Transactions)](#7-experimental-results-954393-untouched-test-transactions)
8. [Streamlit Application & Power BI Report](#8-streamlit-application--power-bi-report)
9. [Dataset Scope & Synthetic Limitation](#9-dataset-scope--synthetic-limitation)
10. [Repository Structure](#10-repository-structure)
11. [Running Locally](#11-running-locally)

---

## 1. System Architecture & Colab–Drive–Local Workflow

Heavy dataset processing and model training run on **Google Colab (T4 GPU)**, with **Google Drive** acting as persistent storage for the raw PaySim CSV, cleaned parquet dataset, trained model artifacts, and evaluation CSVs. The trained artifacts are downloaded locally and served through **Streamlit (`app.py`)** and **Power BI Web**.

```mermaid
flowchart LR
    RAW["Google Drive: PaySim/PS_20174392719_1491204439457_log.csv"] --> EDA["Colab: 01_PaySim_EDA.ipynb"]
    EDA -->|"Cleaned dataset"| GD_PROC["Google Drive: processed/paysim_cleaned_binary.parquet"]
    EDA -->|"EDA summary CSVs"| GD_ART["Google Drive: artifacts/"]
    GD_PROC --> TRAIN["Colab T4 GPU: PaySim_Colab_Training.ipynb + src/"]
    TRAIN -->|"6 Models, Scaler, Graph Context, Metrics"| GD_ART
    GD_ART -->|"Download artifacts/"| ST["Streamlit App (app.py + src/inference.py)"]
    GD_ART -->|"eda_*.csv + evaluation_results.csv"| PBI["Power BI Web Report"]
    PBI -->|"Export PDF to Google Drive"| ST
```

### Google Drive Directory Layout (During Colab Execution)

```text
My Drive/GraphShield_PaySim/
├── project/                  # Uploaded src/ and notebooks/
│   ├── src/
│   └── notebooks/
├── PaySim/                   # Raw PaySim CSV (PS_20174392719_1491204439457_log.csv)
├── processed/                # paysim_cleaned_binary.parquet (from 01_PaySim_EDA.ipynb)
├── artifacts_pilot/          # 25,000-transaction pilot verification artifacts
└── artifacts/                # Final 6 models, preprocessor, schema, graph context, metrics CSVs
```

---

## 2. Why There Are Two Preprocessing Files (`.ipynb` vs `.py`)

GraphShield intentionally separates preprocessing into two complementary files:

| File | Format | Purpose | When It Runs |
| :--- | :--- | :--- | :--- |
| [01_PaySim_EDA.ipynb](file:///Users/jaiswal/Downloads/CyberSentinel/notebooks/01_PaySim_EDA.ipynb) | Jupyter Notebook (`.ipynb`) | **Interactive full-dataset exploration & RAM-safe cleaning** on Colab: per-file `float32`/`int32` downcasting, duplicate removal, correlation computation, account-graph overlap inspection, exporting `eda_*.csv` summaries for Power BI, and saving `paysim_cleaned_binary.parquet`. | Once in **Google Colab** before training |
| [src/preprocessing.py](file:///Users/jaiswal/Downloads/CyberSentinel/src/preprocessing.py) | Python Module (`.py`) | **Reusable, deterministic production preprocessing** imported identically by **both** Colab training (`src/pipeline.py`) and local Streamlit inference (`src/inference.py`). Defines `load_paysim`, `engineer_transaction_features`, `split_data_leakage_free`, and `TransactionPreprocessor` (`SimpleImputer` + `StandardScaler`). | Every time models train **and** every time Streamlit predicts |

```mermaid
flowchart TD
    NB["notebooks/01_PaySim_EDA.ipynb\n(One-time interactive EDA + downcasting + Power BI CSVs)"] --> PQ["paysim_cleaned_binary.parquet"]
    PQ --> PY["src/preprocessing.py\n(Shared deterministic feature engineering + scaling)"]
    PY --> TR["Training Pipeline\n(src/pipeline.py on Colab)"]
    PY --> INF["Live Inference\n(src/inference.py in Streamlit)"]
    TR --> ART["artifacts/preprocessor.joblib\n+ feature_schema.json"]
    ART --> INF
```

Keeping preprocessing inside `src/preprocessing.py` guarantees **zero train–serve skew**: a transaction entered in Streamlit goes through the exact same column normalization, balance-error engineering, one-hot encoding, median imputation, and z-score scaling that was fit on the training split in Colab.

---

## 3. Models Implemented

| Family | Model | Persistence Format | Key Characteristics |
| :--- | :--- | :--- | :--- |
| Traditional ML | Logistic Regression | Joblib (`.joblib`) | Linear baseline (`class_weight="balanced"`, `max_iter=1000`) |
| Traditional ML | Random Forest | Joblib (`.joblib`) | Bagged tree ensemble (`class_weight="balanced"`) |
| Traditional ML | XGBoost | Native JSON (`.json`) | Histogram gradient boosting (`scale_pos_weight`, early stopping) |
| GNN | Graph Convolutional Network (GCN) | PyTorch `state_dict` (`.pt`) | Degree-normalized edge-aware message passing |
| GNN | GraphSAGE | PyTorch `state_dict` (`.pt`) | Inductive mean-aggregation of neighbor + edge embeddings |
| GNN | Graph Attention Network (GAT) | PyTorch `state_dict` (`.pt`) | Multi-head attention over `(sender, receiver, transaction)` |

---

## 4. Leakage-Free Data Engineering & Dataset EDA

```mermaid
flowchart TD
    A["Load PaySim CSV (float32 / int32 downcast)"] --> B["Clean Missing Values & Strip Account IDs"]
    B --> C["Drop Exact Duplicates (Pre-Split)"]
    C --> D["Engineer Row-Level Balance & Time Features"]
    D --> E["Stratified Split: 70% Train / 15% Val / 15% Test"]
    E --> F["Fit SimpleImputer + StandardScaler ONLY on Train"]
    F --> G["Transform Train, Val, Test & Save preprocessor.joblib"]
```

- **Identifier Exclusion for Tabular ML:** `nameOrig`, `nameDest`, raw `type`, and `isFlaggedFraud` are excluded from ML feature matrices so models learn behavioral transaction signatures rather than memorizing account IDs or rule-based flags.
- **Engineered Transaction Features:** `orig_balance_diff`, `orig_balance_error`, `dest_balance_diff`, `dest_balance_error`, `amount_to_orig_balance_ratio`, `amount_to_dest_balance_ratio`, `is_orig_emptied`, `is_dest_merchant`, `log_amount`, `hour_of_day`, and deterministic one-hot `type_*` columns.

### PaySim Dataset Summary (from `artifacts/eda_*.csv`)
- **Total rows:** `6,362,620` (`6,354,407` legitimate | **`8,213`** fraudulent — ~**0.129%** fraud rate)
- **Fraud appears exclusively in two transaction types:**
  - `CASH_OUT`: `4,116` fraudulent (`₹5.99B`) vs `2,233,384` legitimate (`₹388.42B`)
  - `TRANSFER`: `4,097` fraudulent (`₹6.07B`) vs `528,812` legitimate (`₹479.22B`)
- **Top correlated features with fraud:** `orig_balance_diff` (`0.3625`), `amount_to_dest_balance_ratio` (`0.1802`), `amount` (`0.0767`), `is_orig_emptied` (`0.0621`), `dest_balance_error` (`0.0551`).

---

## 5. Account-Transaction Graph Construction & Unseen-Account Handling

While Traditional ML models classify each transaction independently, the three GNNs operate on an **account-transaction graph** built by `src/graph_builder.py`:

```mermaid
flowchart LR
    TR["Training Transactions Only"] --> CTX["AccountGraphContext (graph_context.pt)"]
    CTX -->|"Nodes = Accounts (degree + mean edge stats)"| NX["Known Account Embeddings (known_flag = 1.0)"]
    CTX -->|"Up to 50,000 representative edges"| HE["Historical Graph Edges"]
    Q["Query / Live Transactions"] -->|"Attach new edges"| QG["Combined Query Graph"]
    NX --> QG
    HE --> QG
    UN["Unseen Account ID"] -->|"Cold-start zero vector (known_flag = 0.0)"| QG
    QG --> SUB["_induce_edge_subgraph\n(Active batch nodes only)"]
    SUB --> GNN["TransactionGNN (GCN / GraphSAGE / GAT)"]
    GNN --> OUT["Fraud Probability + unseen_src_mask / unseen_dst_mask"]
```

- **Zero Label Leakage:** Account node embeddings (`log1p(out_deg)`, `log1p(in_deg)`, degree ratio, `known_account_flag`, mean outgoing/incoming standardized edge features) are computed exclusively from training transactions.
- **Memory-Safe Mini-Batching:** `_induce_edge_subgraph` slices `node_x` to only the accounts referenced in each mini-batch (`batch_size=16,384`) or inference chunk (`chunk_size=32,768`), preventing GPU OOM across PaySim's millions of accounts.
- **Cold-Start Unseen Accounts:** Any account not seen during training receives a zero node vector (`known_account_flag = 0.0`) and is explicitly flagged in `unseen_src_mask` / `unseen_dst_mask`.

---

## 6. Training, Shortlisting & Optuna Strategy

```mermaid
flowchart TD
    P["Step 1: Pilot Experiment (25,000 stratified transactions)"] --> B["Step 2: Train Baselines for All 6 Models (Skip Cached)"]
    B --> V["Step 3: Score All 6 on Validation (0.5 * F1 + 0.5 * PR-AUC)"]
    V --> S["Step 4: Shortlist Top 2 Traditional ML + Top 2 GNN"]
    S --> O["Step 5: Optuna TPE Hyperparameter Tuning on Shortlisted 4"]
    O --> F["Step 6: Free train/val graphs (gc.collect) & Build Test Graph"]
    F --> E["Step 7: Final Evaluation on 954,393 Untouched Test Transactions"]
    E --> X["Export evaluation_results.csv, model_configs.json & sample_transactions.csv"]
```

---

## 7. Experimental Results (954,393 Untouched Test Transactions)

Actual experimental results from [artifacts/evaluation_results.csv](file:///Users/jaiswal/Downloads/CyberSentinel/artifacts/evaluation_results.csv) (`953,161` Legitimate + `1,232` Fraudulent test transactions):

| Model | Family | Tuned | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TP | FP | FN | Latency (ms/tx) | Size (KB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | Traditional ML | True | 0.99999 | 1.0000 | 0.9959 | **0.9980** | 0.9988 | 0.9972 | 1,227 | 0 | 5 | 0.0036 | 1,605.0 |
| XGBoost | Traditional ML | True | 0.99999 | 0.9968 | 0.9959 | 0.9963 | **0.9998** | **0.9982** | 1,227 | 4 | 5 | 0.0005 | 808.0 |
| GraphSAGE | GNN | True | 0.99950 | 0.7677 | 0.8823 | **0.8210** | 0.9984 | **0.9037** | 1,087 | 329 | 145 | 0.0058 | 45.1 |
| GCN | GNN | True | 0.99882 | 0.5362 | 0.6380 | 0.5827 | 0.9985 | 0.5484 | 786 | 680 | 446 | 0.0067 | 39.7 |
| Logistic Regression | Traditional ML | False | 0.97317 | 0.0455 | 0.9911 | 0.0871 | 0.9966 | 0.6162 | 1,221 | 25,598 | 11 | **0.0001** | **1.0** |
| GAT | GNN | False | 0.99857 | 0.0000 | 0.0000 | 0.0000 | 0.9781 | 0.0623 | 0 | 132 | 1,232 | 0.0470 | 172.9 |

```mermaid
xychart-beta
    title "Test PR-AUC Across All 6 Models (954,393 PaySim Test Transactions)"
    x-axis ["LogReg", "RandFor", "XGBoost", "GCN", "GraphSAGE", "GAT"]
    y-axis "PR-AUC" 0 --> 1.05
    bar [0.6162, 0.9972, 0.9982, 0.5484, 0.9037, 0.0623]
```

### Key Observations
- **Why Accuracy Alone Misleads:** Even the untuned GAT gets `99.86%` accuracy by predicting nearly all transactions as legitimate — demonstrating why **PR-AUC**, **F1-Score**, and **Recall** are essential for severely imbalanced fraud data (`0.13%` fraud).
- **Traditional ML vs GNN on PaySim:** **XGBoost** (`0.9982` PR-AUC, `0.0005 ms/tx`) and **Random Forest** (`0.9980` F1, `0` false positives) excel because PaySim's fraud signal is strongly encoded in single-transaction balance changes (`orig_balance_diff`, emptied sender accounts). Among GNNs, **GraphSAGE** (`0.9037` PR-AUC, `45.1 KB`) clearly outperforms GCN (`0.5484`) and GAT (`0.0623`), as inductive mean aggregation generalizes better across PaySim's sparse, mostly single-use customer accounts.

---

## 8. Streamlit Application & Power BI Report

- **Dataset & Prediction (`app.py`):** Direct links to open both notebooks in Google Colab, browse `sample_transactions.csv`, edit any transaction or engineered feature, click **Predict & Compare All 6 Models**, inspect per-model fraud probabilities, and view the interactive Plotly/NetworkX account graph.
- **Evaluation & Power BI (`app.py`):** Top KPI cards (`Best F1-Score`, `Best PR-AUC`, `Fastest Inference`, `Smallest Model`), embedded Power BI PDF report from Google Drive (plus direct link), grouped metric comparison chart, raw evaluation table, and GNN epoch learning curves (from `model_configs.json`).
- **History (`app.py`):** Logs predictions in `artifacts/prediction_history.csv`.

---

## 9. Dataset Scope & Synthetic Limitation

GraphShield uses the **PaySim** mobile-money dataset (`PS_20174392719_1491204439457_log.csv`). Because PaySim is **synthetic** (generated from an agent-based simulator), these benchmark results demonstrate pipeline correctness and comparative model behavior—they do **not** by themselves prove real-world production banking effectiveness.

---

## 10. Repository Structure

```text
GraphShield/
├── .streamlit/
│   └── config.toml                         # Clean light theme configuration
├── artifacts/                              # Trained models, preprocessor, schema, graph context, metrics CSVs
├── notebooks/
│   ├── 01_PaySim_EDA.ipynb                 # Full-dataset Colab EDA & Power BI CSV export
│   └── PaySim_Colab_Training.ipynb         # Pilot + full Colab GPU training & Optuna tuning
├── src/
│   ├── config.py                           # Paths, model registry, artifact filenames, split ratios
│   ├── preprocessing.py                    # Shared leakage-free cleaning, feature engineering & scaling
│   ├── graph_builder.py                    # AccountGraphContext & unseen-account cold-start handling
│   ├── models_ml.py                        # Logistic Regression, Random Forest, XGBoost + Optuna
│   ├── models_gnn.py                       # Pure-PyTorch GCN, GraphSAGE, GAT + subgraph mini-batching
│   ├── evaluation.py                       # 12 evaluation metrics + CSV export
│   ├── pipeline.py                         # End-to-end training, progress bar, shortlisting & test eval
│   └── inference.py                        # Unified inference engine for Streamlit
├── tests/
│   └── test_pipeline.py                    # End-to-end synthetic pilot verification suite
├── app.py                                  # Integrated 3-tab Streamlit web application
├── requirements.txt                        # Python dependencies (pinned scikit-learn==1.6.1)
├── .gitignore                              # Excludes secrets, raw datasets, caches & runtime logs
└── README.md                               # Project documentation
```

---

## 11. Running Locally

```bash
pip install -r requirements.txt
python -m pytest -v
python -m streamlit run app.py
```

*Note:* `requirements.txt` pins `scikit-learn==1.6.1` to match Google Colab's training environment and prevent `joblib` unpickling mismatches (`TypeError: __cinit__() takes exactly 4 positional arguments (3 given)`). Also note that `artifacts/graph_context.pt` (~1.3 GB) exceeds GitHub's 100 MB per-file limit, so keep it on Google Drive or Git LFS if pushing to a remote repository.
