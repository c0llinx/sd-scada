# Copyright 2024 SD-SCADA Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LSTM-based time-series load predictor with EMA fallback.

Maintains a per-node sliding window of CPU-utilization observations and
trains a lightweight PyTorch LSTM to forecast future load.  When LSTM
inference would exceed a latency budget (200 us), or when insufficient
history is available, the predictor falls back to an exponential moving
average (EMA) model.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# LSTM model definition
# ---------------------------------------------------------------------------

class _LSTMForecaster(nn.Module):
    """Small LSTM network for univariate time-series forecasting.

    Architecture:
        input (1) -> LSTM(hidden, num_layers) -> Linear(1) -> Sigmoid

    The Sigmoid output constrains predictions to ``[0, 1]``, matching the
    utilization ratio domain.
    """

    def __init__(self, hidden_size: int = 64, num_layers: int = 2) -> None:
        """Initialize the LSTM forecaster.

        Args:
            hidden_size: Number of LSTM hidden units per layer.
            num_layers: Number of stacked LSTM layers.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(batch, seq_len, 1)``.

        Returns:
            Predictions of shape ``(batch, 1)`` in ``[0, 1]``.
        """
        # lstm_out: (batch, seq_len, hidden_size)
        lstm_out, _ = self.lstm(x)
        # Take the last time-step.
        last_hidden = lstm_out[:, -1, :]
        out = self.fc(last_hidden)
        return self.sigmoid(out)


# ---------------------------------------------------------------------------
# LoadPredictor
# ---------------------------------------------------------------------------

class LoadPredictor:
    """Per-node LSTM load predictor with EMA fallback.

    Each node's utilization history is stored in a fixed-size numpy sliding
    window.  The LSTM model is shared across all nodes (single model,
    node-agnostic features) and is trained incrementally on recent data.

    Args:
        config: Dictionary with predictor hyperparameters.  Expected keys
            (all optional with defaults):

            * ``lookback_window`` (int): Number of past observations per
              prediction.  Default ``50``.
            * ``prediction_horizon`` (int): Steps to forecast.  Default ``10``.
            * ``hidden_size`` (int): LSTM hidden units.  Default ``64``.
            * ``num_layers`` (int): LSTM layers.  Default ``2``.
            * ``learning_rate`` (float): Adam LR.  Default ``0.001``.
            * ``retrain_interval`` (int): Observations between retraining
              passes.  Default ``100``.

        num_nodes: Number of compute nodes in the system.

    Example:
        >>> pred = LoadPredictor(config={"lookback_window": 20}, num_nodes=10)
        >>> pred.update("edge_0", utilization=0.45, timestamp_us=1000)
        >>> forecast = pred.predict("edge_0", horizon=5)
    """

    # Maximum acceptable LSTM inference latency in microseconds.
    _INFERENCE_BUDGET_US: int = 200

    def __init__(self, config: Optional[Dict[str, Any]] = None, num_nodes: int = 16) -> None:
        if config is None:
            config = {}
        predictor_cfg = config.get("predictor", config)

        self._lookback: int = int(predictor_cfg.get("lookback_window", 50))
        self._horizon: int = int(predictor_cfg.get("prediction_horizon", 10))
        self._hidden_size: int = int(predictor_cfg.get("hidden_size", 64))
        self._num_layers: int = int(predictor_cfg.get("num_layers", 2))
        self._lr: float = float(predictor_cfg.get("learning_rate", 0.001))
        self._retrain_interval: int = int(
            predictor_cfg.get("retrain_interval", 100)
        )
        self._num_nodes: int = num_nodes

        # Per-node sliding windows: node_id -> numpy array of utilizations.
        self._windows: Dict[str, np.ndarray] = {}
        # Per-node write cursors and observation counts.
        self._cursors: Dict[str, int] = {}
        self._counts: Dict[str, int] = {}

        # Per-node EMA values.
        self._ema_values: Dict[str, float] = {}

        # Per-node prediction error accumulators.
        self._errors_sq: Dict[str, List[float]] = {}
        self._errors_abs: Dict[str, List[float]] = {}

        # Global observation counter for retrain scheduling.
        self._global_obs_count: int = 0

        # Build model.
        self._device = torch.device("cpu")
        self._model: _LSTMForecaster = self._build_model()
        self._optimizer = torch.optim.Adam(
            self._model.parameters(), lr=self._lr
        )
        self._loss_fn = nn.MSELoss()

        # Last training loss.
        self._last_train_loss: float = float("inf")

    # ------------------------------------------------------------------
    # Model construction
    # ------------------------------------------------------------------

    def _build_model(self) -> _LSTMForecaster:
        """Construct and return the LSTM forecasting model.

        Returns:
            An :class:`_LSTMForecaster` instance on the configured device.
        """
        model = _LSTMForecaster(
            hidden_size=self._hidden_size,
            num_layers=self._num_layers,
        )
        model.to(self._device)
        model.eval()
        return model

    # ------------------------------------------------------------------
    # Observation ingestion
    # ------------------------------------------------------------------

    def update(
        self,
        node_id: str,
        utilization: float,
        timestamp_us: int = 0,
    ) -> None:
        """Record a new utilization observation for a node.

        Appends the sample to the node's sliding window and updates the
        EMA.  If the global observation count reaches the retrain interval,
        an incremental training pass is triggered automatically.

        Args:
            node_id: Identifier of the compute node.
            utilization: CPU utilization ratio in ``[0.0, 1.0]``.
            timestamp_us: Simulation timestamp of the observation.
        """
        utilization = float(max(0.0, min(1.0, utilization)))

        # Lazy initialization of per-node state.
        if node_id not in self._windows:
            # Allocate a fixed-size circular buffer.
            buf_size = max(self._lookback * 4, 200)
            self._windows[node_id] = np.zeros(buf_size, dtype=np.float64)
            self._cursors[node_id] = 0
            self._counts[node_id] = 0
            self._ema_values[node_id] = utilization
            self._errors_sq[node_id] = []
            self._errors_abs[node_id] = []

        buf = self._windows[node_id]
        cursor = self._cursors[node_id]

        buf[cursor % len(buf)] = utilization
        self._cursors[node_id] = cursor + 1
        self._counts[node_id] += 1

        # Update EMA.
        alpha = 0.3
        self._ema_values[node_id] = (
            alpha * utilization + (1.0 - alpha) * self._ema_values[node_id]
        )

        # Check whether a retrain is due.
        self._global_obs_count += 1
        if self._global_obs_count % self._retrain_interval == 0:
            self.retrain()

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, node_id: str, horizon: Optional[int] = None) -> np.ndarray:
        """Predict future utilization for a single node.

        Uses the LSTM if sufficient history exists and inference fits within
        the latency budget.  Falls back to EMA otherwise.

        Args:
            node_id: Identifier of the compute node.
            horizon: Number of future steps to forecast.

        Returns:
            1-D numpy array of length *horizon* with predicted utilization
            values in ``[0.0, 1.0]``.
        """
        if horizon is None:
            horizon = self._horizon
        if horizon <= 0:
            return np.array([], dtype=np.float64)

        count = self._counts.get(node_id, 0)

        # Fall back to EMA if insufficient history.
        if count < self._lookback:
            return self._fallback_ema_array(node_id, horizon)

        # Extract the most recent lookback window.
        window = self._get_recent_window(node_id, self._lookback)

        # Attempt LSTM inference within budget.
        t0 = time.perf_counter_ns()
        try:
            predictions = self._lstm_predict(window, horizon)
        except Exception:
            return self._fallback_ema_array(node_id, horizon)

        elapsed_us = (time.perf_counter_ns() - t0) / 1_000
        if elapsed_us > self._INFERENCE_BUDGET_US:
            # LSTM was too slow; fall back for this call and return EMA.
            return self._fallback_ema_array(node_id, horizon)

        # Track prediction error for the first-step prediction vs. next
        # actual observation (will be computed on next update).
        return predictions

    def predict_all(self, horizon: int = 10) -> Dict[str, np.ndarray]:
        """Predict future utilization for all known nodes.

        Args:
            horizon: Number of future steps to forecast.

        Returns:
            Dictionary mapping node IDs to prediction arrays.
        """
        results: Dict[str, np.ndarray] = {}
        for node_id in self._windows:
            results[node_id] = self.predict(node_id, horizon)
        return results

    # ------------------------------------------------------------------
    # Incremental training
    # ------------------------------------------------------------------

    def retrain(self, node_id: Optional[str] = None) -> float:
        """Perform one incremental training epoch on recent data.

        Collects training sequences from all nodes that have sufficient
        history, constructs mini-batches, and runs a single epoch of
        supervised training.

        Returns:
            Average training loss (MSE).  Returns ``inf`` if no training
            data is available.
        """
        sequences_x: List[np.ndarray] = []
        sequences_y: List[float] = []

        for node_id in self._windows:
            count = self._counts.get(node_id, 0)
            if count < self._lookback + 1:
                continue
            # Build training pairs from the sliding window.
            window = self._get_recent_window(
                node_id, min(count, self._lookback * 4)
            )
            for i in range(len(window) - self._lookback):
                x = window[i : i + self._lookback]
                y = window[i + self._lookback]
                sequences_x.append(x)
                sequences_y.append(y)

        if not sequences_x:
            return float("inf")

        # Limit training set to prevent excessive computation.
        max_samples = 512
        if len(sequences_x) > max_samples:
            indices = np.random.choice(
                len(sequences_x), max_samples, replace=False
            )
            sequences_x = [sequences_x[i] for i in indices]
            sequences_y = [sequences_y[i] for i in indices]

        # Convert to tensors.
        x_tensor = torch.tensor(
            np.array(sequences_x), dtype=torch.float32, device=self._device
        ).unsqueeze(-1)  # (N, lookback, 1)
        y_tensor = torch.tensor(
            np.array(sequences_y), dtype=torch.float32, device=self._device
        ).unsqueeze(-1)  # (N, 1)

        # Training step.
        self._model.train()
        self._optimizer.zero_grad()
        predictions = self._model(x_tensor)
        loss = self._loss_fn(predictions, y_tensor)
        loss.backward()
        # Gradient clipping for stability.
        torch.nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=1.0)
        self._optimizer.step()
        self._model.eval()

        self._last_train_loss = float(loss.item())
        return self._last_train_loss

    # ------------------------------------------------------------------
    # Error metrics
    # ------------------------------------------------------------------

    def get_prediction_error(self) -> Dict[str, float]:
        """Return prediction error metrics (RMSE and MAE) per node.

        Returns:
            Dictionary mapping node IDs to dictionaries with ``"rmse"`` and
            ``"mae"`` keys.  Nodes with no error data are omitted.
        """
        result: Dict[str, float] = {}
        for node_id in self._errors_sq:
            sq = self._errors_sq[node_id]
            ab = self._errors_abs[node_id]
            if sq:
                rmse = float(np.sqrt(np.mean(sq)))
                mae = float(np.mean(ab))
                result[node_id] = {"rmse": rmse, "mae": mae}  # type: ignore[assignment]
        return result

    # ------------------------------------------------------------------
    # EMA fallback
    # ------------------------------------------------------------------

    def _fallback_ema(self, node_id: str, alpha: float = 0.3) -> float:
        """Return the current EMA value for a node.

        Args:
            node_id: Identifier of the compute node.
            alpha: Smoothing factor (not used here; EMA is maintained
                incrementally in :meth:`update`).

        Returns:
            Latest EMA value, or ``0.5`` if the node has no observations.
        """
        return self._ema_values.get(node_id, 0.5)

    def _fallback_ema_array(
        self, node_id: str, horizon: int
    ) -> np.ndarray:
        """Return a constant EMA forecast for *horizon* steps.

        Args:
            node_id: Identifier of the compute node.
            horizon: Number of steps.

        Returns:
            1-D numpy array of length *horizon* filled with the EMA value.
        """
        ema_val = self._fallback_ema(node_id)
        return np.full(horizon, ema_val, dtype=np.float64)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_recent_window(self, node_id: str, length: int) -> np.ndarray:
        """Extract the most recent *length* observations from a node's buffer.

        Args:
            node_id: Identifier of the compute node.
            length: Number of samples to retrieve.

        Returns:
            1-D numpy array of utilization values (oldest first).
        """
        buf = self._windows[node_id]
        cursor = self._cursors[node_id]
        count = self._counts[node_id]
        n = min(length, count, len(buf))
        indices = [(cursor - n + i) % len(buf) for i in range(n)]
        return buf[indices].copy()

    def _lstm_predict(
        self, window: np.ndarray, horizon: int
    ) -> np.ndarray:
        """Run multi-step LSTM inference.

        Uses autoregressive decoding: the predicted value at each step is
        appended to the input window for the next step.

        Args:
            window: 1-D array of recent observations (length >= lookback).
            horizon: Number of future steps.

        Returns:
            1-D numpy array of length *horizon* with predictions in ``[0, 1]``.
        """
        self._model.eval()
        current_window = window[-self._lookback :].copy()
        predictions: List[float] = []

        with torch.no_grad():
            for _ in range(horizon):
                x = torch.tensor(
                    current_window.reshape(1, -1, 1),
                    dtype=torch.float32,
                    device=self._device,
                )
                pred = self._model(x)
                pred_val = float(pred.item())
                pred_val = max(0.0, min(1.0, pred_val))
                predictions.append(pred_val)
                # Shift window.
                current_window = np.append(current_window[1:], pred_val)

        return np.array(predictions, dtype=np.float64)

    def __repr__(self) -> str:
        return (
            f"LoadPredictor(lookback={self._lookback}, "
            f"horizon={self._horizon}, nodes={len(self._windows)}, "
            f"last_loss={self._last_train_loss:.6f})"
        )
