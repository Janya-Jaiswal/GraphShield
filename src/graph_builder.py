"""Account-transaction graph construction with explicit unseen-account handling for GNNs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import ARTIFACTS_DIR, DST_ACCOUNT_COL, GRAPH_CONTEXT_FILE, SRC_ACCOUNT_COL


@dataclass
class GraphData:
    """Container for account-transaction graph tensors."""

    node_x: torch.Tensor          # [num_nodes, node_dim]
    edge_index: torch.Tensor      # [2, num_edges] (sender, receiver)
    edge_attr: torch.Tensor       # [num_edges, edge_dim]
    y: torch.Tensor | None        # [num_edges] binary labels (optional at inference)
    target_edge_mask: torch.Tensor  # [num_edges] bool mask for query/target edges
    unseen_src_mask: np.ndarray | None = None
    unseen_dst_mask: np.ndarray | None = None


class AccountGraphContext:
    """Stores training-derived account representations and historical edges for GNN inference."""

    def __init__(
        self,
        account_to_id: dict[str, int],
        node_x: torch.Tensor,
        hist_edge_index: torch.Tensor,
        hist_edge_attr: torch.Tensor,
        edge_dim: int,
    ) -> None:
        self.account_to_id = account_to_id
        self.node_x = node_x
        self.hist_edge_index = hist_edge_index
        self.hist_edge_attr = hist_edge_attr
        self.edge_dim = edge_dim
        self.node_dim = int(node_x.shape[1])

    @classmethod
    def build_from_train(
        cls,
        train_df: pd.DataFrame,
        X_train: np.ndarray,
        max_hist_edges: int = 50_000,
        seed: int = 42,
    ) -> "AccountGraphContext":
        """Build historical account graph strictly from training transactions (no val/test leakage)."""
        src_accs = train_df[SRC_ACCOUNT_COL].astype(str).tolist()
        dst_accs = train_df[DST_ACCOUNT_COL].astype(str).tolist()
        unique_accs = sorted(set(src_accs) | set(dst_accs))
        account_to_id = {acc: idx for idx, acc in enumerate(unique_accs)}

        src_ids = torch.tensor([account_to_id[acc] for acc in src_accs], dtype=torch.long)
        dst_ids = torch.tensor([account_to_id[acc] for acc in dst_accs], dtype=torch.long)
        edge_attr = torch.tensor(X_train, dtype=torch.float32)

        num_nodes = len(unique_accs)
        edge_dim = int(X_train.shape[1])

        # Label-free structural + aggregated transaction features per account
        out_deg = torch.zeros(num_nodes, dtype=torch.float32)
        in_deg = torch.zeros(num_nodes, dtype=torch.float32)
        ones = torch.ones(len(src_ids), dtype=torch.float32)
        out_deg.index_add_(0, src_ids, ones)
        in_deg.index_add_(0, dst_ids, ones)

        out_sum = torch.zeros((num_nodes, edge_dim), dtype=torch.float32)
        in_sum = torch.zeros((num_nodes, edge_dim), dtype=torch.float32)
        out_sum.index_add_(0, src_ids, edge_attr)
        in_sum.index_add_(0, dst_ids, edge_attr)

        out_mean = out_sum / out_deg.clamp(min=1.0).unsqueeze(1)
        in_mean = in_sum / in_deg.clamp(min=1.0).unsqueeze(1)

        total_deg = out_deg + in_deg
        struct_feats = torch.stack(
            [
                torch.log1p(out_deg),
                torch.log1p(in_deg),
                out_deg / (total_deg + 1.0),
                torch.ones(num_nodes, dtype=torch.float32),  # known_account_flag = 1.0
            ],
            dim=1,
        )
        node_x = torch.cat([struct_feats, out_mean, in_mean], dim=1)

        # Keep a representative historical edge subset for inductive inference context
        num_edges = len(src_ids)
        if num_edges > max_hist_edges:
            rng = np.random.default_rng(seed)
            keep_idx = torch.tensor(
                np.sort(rng.choice(num_edges, size=max_hist_edges, replace=False)),
                dtype=torch.long,
            )
            hist_edge_index = torch.stack([src_ids[keep_idx], dst_ids[keep_idx]], dim=0)
            hist_edge_attr = edge_attr[keep_idx]
        else:
            hist_edge_index = torch.stack([src_ids, dst_ids], dim=0)
            hist_edge_attr = edge_attr

        return cls(
            account_to_id=account_to_id,
            node_x=node_x,
            hist_edge_index=hist_edge_index,
            hist_edge_attr=hist_edge_attr,
            edge_dim=edge_dim,
        )

    def build_train_graph(
        self, train_df: pd.DataFrame, X_train: np.ndarray, y_train: np.ndarray
    ) -> GraphData:
        """Build full training graph."""
        src_ids = torch.tensor(
            [self.account_to_id[acc] for acc in train_df[SRC_ACCOUNT_COL].astype(str)],
            dtype=torch.long,
        )
        dst_ids = torch.tensor(
            [self.account_to_id[acc] for acc in train_df[DST_ACCOUNT_COL].astype(str)],
            dtype=torch.long,
        )
        edge_index = torch.stack([src_ids, dst_ids], dim=0)
        edge_attr = torch.tensor(X_train, dtype=torch.float32)
        y = torch.tensor(y_train, dtype=torch.long)
        mask = torch.ones(len(y), dtype=torch.bool)
        return GraphData(
            node_x=self.node_x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y,
            target_edge_mask=mask,
        )

    def build_query_graph(
        self,
        df: pd.DataFrame,
        X: np.ndarray,
        y: np.ndarray | None = None,
    ) -> GraphData:
        """
        Attach query transactions (val, test, or live inference) onto the historical graph context.
        Unseen accounts receive cold-start zero embeddings (known_account_flag = 0.0)
        and are tracked in unseen_src_mask / unseen_dst_mask.
        """
        src_accs = (
            df[SRC_ACCOUNT_COL].astype(str).tolist()
            if SRC_ACCOUNT_COL in df.columns
            else [f"unseen_src_{i}" for i in range(len(df))]
        )
        dst_accs = (
            df[DST_ACCOUNT_COL].astype(str).tolist()
            if DST_ACCOUNT_COL in df.columns
            else [f"unseen_dst_{i}" for i in range(len(df))]
        )

        unseen_src_mask = np.array([acc not in self.account_to_id for acc in src_accs], dtype=bool)
        unseen_dst_mask = np.array([acc not in self.account_to_id for acc in dst_accs], dtype=bool)

        local_acc_to_id = dict(self.account_to_id)
        next_id = len(local_acc_to_id)
        for acc in src_accs + dst_accs:
            if acc not in local_acc_to_id:
                local_acc_to_id[acc] = next_id
                next_id += 1

        num_unseen = next_id - len(self.account_to_id)
        if num_unseen > 0:
            unseen_node_x = torch.zeros((num_unseen, self.node_dim), dtype=torch.float32)
            node_x = torch.cat([self.node_x, unseen_node_x], dim=0)
        else:
            node_x = self.node_x

        q_src = torch.tensor([local_acc_to_id[acc] for acc in src_accs], dtype=torch.long)
        q_dst = torch.tensor([local_acc_to_id[acc] for acc in dst_accs], dtype=torch.long)
        q_edge_index = torch.stack([q_src, q_dst], dim=0)
        q_edge_attr = torch.tensor(X, dtype=torch.float32)

        edge_index = torch.cat([self.hist_edge_index, q_edge_index], dim=1)
        edge_attr = torch.cat([self.hist_edge_attr, q_edge_attr], dim=0)

        num_hist = self.hist_edge_index.shape[1]
        num_query = q_edge_index.shape[1]
        target_mask = torch.cat(
            [
                torch.zeros(num_hist, dtype=torch.bool),
                torch.ones(num_query, dtype=torch.bool),
            ]
        )

        y_tensor = torch.tensor(y, dtype=torch.long) if y is not None else None
        return GraphData(
            node_x=node_x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y_tensor,
            target_edge_mask=target_mask,
            unseen_src_mask=unseen_src_mask,
            unseen_dst_mask=unseen_dst_mask,
        )

    def save(self, artifacts_dir: Path | str = ARTIFACTS_DIR) -> Path:
        out_dir = Path(artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / GRAPH_CONTEXT_FILE
        torch.save(
            {
                "account_to_id": self.account_to_id,
                "node_x": self.node_x,
                "hist_edge_index": self.hist_edge_index,
                "hist_edge_attr": self.hist_edge_attr,
                "edge_dim": self.edge_dim,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, artifacts_dir: Path | str = ARTIFACTS_DIR) -> "AccountGraphContext":
        path = Path(artifacts_dir) / GRAPH_CONTEXT_FILE
        payload = torch.load(path, map_location="cpu", weights_only=False)
        acc_map = payload.get("account_to_id", payload.get("ip_to_id", {}))
        return cls(
            account_to_id=acc_map,
            node_x=payload["node_x"],
            hist_edge_index=payload["hist_edge_index"],
            hist_edge_attr=payload["hist_edge_attr"],
            edge_dim=payload["edge_dim"],
        )


HostGraphContext = AccountGraphContext
