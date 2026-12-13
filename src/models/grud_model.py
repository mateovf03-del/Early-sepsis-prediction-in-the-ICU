"""Compact PyTorch GRU-D implementation for irregular, incomplete sequences."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class GRUDNetwork(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden_size: int,
        dropout: float,
        feature_means: np.ndarray,
        use_patterns: bool = True,
        delta_means: np.ndarray | None = None,
        delta_scales: np.ndarray | None = None,
    ):
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.use_patterns = use_patterns
        self.register_buffer(
            "feature_means", torch.as_tensor(feature_means, dtype=torch.float32)
        )
        self.register_buffer(
            "delta_means",
            torch.as_tensor(
                np.zeros(n_features) if delta_means is None else delta_means,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "delta_scales",
            torch.as_tensor(
                np.ones(n_features) if delta_scales is None else delta_scales,
                dtype=torch.float32,
            ),
        )
        if use_patterns:
            self.input_decay_weight = nn.Parameter(torch.full((n_features,), 0.01))
            self.input_decay_bias = nn.Parameter(torch.zeros(n_features))
            self.hidden_decay_weight = nn.Parameter(torch.full((hidden_size,), 0.01))
            self.hidden_decay_bias = nn.Parameter(torch.zeros(hidden_size))
        self.x_to_gates = nn.Linear(n_features, hidden_size * 3)
        self.h_to_gates = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        if self.use_patterns:
            values = sequence[..., : self.n_features]
            masks = sequence[..., self.n_features : 2 * self.n_features]
            delta = torch.clamp(
                sequence[..., 2 * self.n_features :] * self.delta_scales
                + self.delta_means,
                min=0.0,
            )
        else:
            values = sequence
            masks = torch.ones_like(values)
            delta = torch.zeros_like(values)
        batch, steps, _ = values.shape
        hidden = values.new_zeros((batch, self.hidden_size))
        outputs = []
        for hour in range(steps):
            x = values[:, hour, :]
            mask = masks[:, hour, :]
            elapsed = delta[:, hour, :]
            if self.use_patterns:
                gamma_x = torch.exp(
                    -torch.relu(
                        elapsed * self.input_decay_weight + self.input_decay_bias
                    )
                )
                x = mask * x + (1.0 - mask) * (
                    gamma_x * x + (1.0 - gamma_x) * self.feature_means
                )
                hidden_elapsed = elapsed.mean(dim=1, keepdim=True)
                gamma_h = torch.exp(
                    -torch.relu(
                        hidden_elapsed * self.hidden_decay_weight
                        + self.hidden_decay_bias
                    )
                )
                hidden = gamma_h * hidden
            x_r, x_z, x_n = self.x_to_gates(x).chunk(3, dim=1)
            h_r, h_z, h_n = self.h_to_gates(hidden).chunk(3, dim=1)
            reset = torch.sigmoid(x_r + h_r)
            update = torch.sigmoid(x_z + h_z)
            candidate = torch.tanh(x_n + reset * h_n)
            hidden = update * hidden + (1.0 - update) * candidate
            outputs.append(self.output(self.dropout(hidden)).squeeze(-1))
        return torch.stack(outputs, dim=1)


class GRUDModel:
    def __init__(
        self,
        n_features: int,
        feature_means: np.ndarray,
        config: dict,
        seed: int,
        use_patterns: bool = True,
        device: str | None = None,
        delta_means: np.ndarray | None = None,
        delta_scales: np.ndarray | None = None,
    ):
        self.seed = seed
        self.use_patterns = use_patterns
        self.n_features = n_features
        self.config = config
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.network = GRUDNetwork(
            n_features=n_features,
            hidden_size=config["hidden_size"],
            dropout=config["dropout"],
            feature_means=feature_means,
            use_patterns=use_patterns,
            delta_means=delta_means,
            delta_scales=delta_scales,
        ).to(self.device)

    def fit(self, sequences: dict[str, np.ndarray], records) -> "GRUDModel":
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False

        ids = [record.patient_id for record in records]
        labels = {record.patient_id: record.labels for record in records}
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config["weight_decay"],
        )
        all_y = np.concatenate([labels[patient_id] for patient_id in ids])
        positives = max(int(all_y.sum()), 1)
        negatives = max(len(all_y) - int(all_y.sum()), 1)
        pos_weight = torch.tensor(
            [negatives / positives], dtype=torch.float32, device=self.device
        )
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=pos_weight if self.config["positive_class_weight"] else None,
            reduction="none",
        )
        rng = np.random.default_rng(self.seed)
        self.network.train()
        for _ in range(self.config["epochs"]):
            order = rng.permutation(ids)
            for start in range(0, len(order), self.config["batch_size"]):
                batch_ids = order[start : start + self.config["batch_size"]]
                x = pad_sequence(
                    [
                        torch.as_tensor(sequences[patient_id], dtype=torch.float32)
                        for patient_id in batch_ids
                    ],
                    batch_first=True,
                ).to(self.device)
                y = pad_sequence(
                    [
                        torch.as_tensor(labels[patient_id], dtype=torch.float32)
                        for patient_id in batch_ids
                    ],
                    batch_first=True,
                ).to(self.device)
                lengths = torch.tensor(
                    [len(labels[patient_id]) for patient_id in batch_ids],
                    device=self.device,
                )
                mask = (
                    torch.arange(y.shape[1], device=self.device)[None, :]
                    < lengths[:, None]
                )
                optimizer.zero_grad(set_to_none=True)
                logits = self.network(x)
                loss = (criterion(logits, y) * mask).sum() / mask.sum().clamp_min(1)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, sequences: dict[str, np.ndarray], records) -> dict[str, np.ndarray]:
        self.network.eval()
        probabilities = {}
        with torch.no_grad():
            for record in records:
                x = torch.as_tensor(
                    sequences[record.patient_id][None, :, :], dtype=torch.float32
                ).to(self.device)
                probabilities[record.patient_id] = (
                    torch.sigmoid(self.network(x)[0])
                    .cpu()
                    .numpy()
                    .astype(float)
                )
        return probabilities
