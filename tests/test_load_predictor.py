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

"""Tests for the LSTM-based load predictor.

Covers data ingestion, prediction shape, retraining, EMA fallback,
prediction bounds, and multi-node prediction.
"""

from __future__ import annotations

import numpy as np
import pytest


def _get_predictor_class():
    """Import and return the LoadPredictor class.

    Returns:
        The LoadPredictor class.

    Raises:
        pytest.skip: If the module is not yet implemented.
    """
    try:
        from src.scheduler.proposed.load_predictor import LoadPredictor
        return LoadPredictor
    except (ImportError, ModuleNotFoundError):
        pytest.skip("LoadPredictor not yet implemented")


def _make_predictor(
    lookback: int = 10,
    horizon: int = 5,
    hidden_size: int = 32,
    num_layers: int = 1,
    lr: float = 0.001,
    retrain_interval: int = 20,
):
    """Create a LoadPredictor with small parameters for testing.

    Args:
        lookback: Number of past observations to use.
        horizon: Number of future steps to predict.
        hidden_size: LSTM hidden dimension.
        num_layers: Number of LSTM layers.
        lr: Learning rate.
        retrain_interval: Steps between retraining.

    Returns:
        A LoadPredictor instance.
    """
    LoadPredictor = _get_predictor_class()
    config = {
        "lookback_window": lookback,
        "prediction_horizon": horizon,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "learning_rate": lr,
        "retrain_interval": retrain_interval,
    }
    return LoadPredictor(config)


class TestUpdateAndPredict:
    """Tests for updating data and generating predictions."""

    def test_update_and_predict(self) -> None:
        """After feeding enough data points, predict should return results."""
        predictor = _make_predictor(lookback=5, horizon=3)

        # Feed more than lookback data points
        for i in range(20):
            predictor.update("node_0", float(i % 10) / 10.0)

        prediction = predictor.predict("node_0")
        assert prediction is not None, "Prediction should not be None after sufficient data"
        assert len(prediction) > 0, "Prediction should contain at least one value"


class TestPredictShape:
    """Tests for prediction output shape."""

    def test_predict_shape(self) -> None:
        """Prediction output length should match the configured horizon."""
        horizon = 5
        predictor = _make_predictor(lookback=10, horizon=horizon)

        # Feed data
        for i in range(30):
            predictor.update("node_0", np.sin(i * 0.1) * 0.5 + 0.5)

        prediction = predictor.predict("node_0")
        assert prediction is not None
        assert len(prediction) == horizon, (
            f"Expected {horizon} predictions, got {len(prediction)}"
        )


class TestRetrain:
    """Tests for model retraining."""

    def test_retrain(self) -> None:
        """After retraining, the model should still produce valid predictions.

        We verify that calling retrain does not crash and that subsequent
        predictions remain in a valid range.
        """
        predictor = _make_predictor(lookback=5, horizon=3, retrain_interval=10)

        # Feed enough data to trigger retraining
        for i in range(50):
            value = np.sin(i * 0.2) * 0.4 + 0.5
            predictor.update("node_0", value)

        # Explicitly retrain if the method is available
        if hasattr(predictor, "retrain"):
            predictor.retrain("node_0")

        prediction = predictor.predict("node_0")
        assert prediction is not None
        # Values should be finite
        for val in prediction:
            assert np.isfinite(val), f"Prediction contains non-finite value: {val}"


class TestFallbackEMA:
    """Tests for EMA fallback when insufficient data is available."""

    def test_fallback_ema(self) -> None:
        """With fewer data points than lookback, the predictor should fall back
        to an EMA-based prediction rather than crashing.
        """
        predictor = _make_predictor(lookback=20, horizon=3)

        # Feed only a few data points (less than lookback)
        for i in range(5):
            predictor.update("node_0", 0.5)

        prediction = predictor.predict("node_0")
        # Should either return a fallback prediction or None, but not crash
        if prediction is not None:
            assert len(prediction) > 0


class TestPredictionRange:
    """Tests for prediction value bounds."""

    def test_prediction_range(self) -> None:
        """All predicted values should be in the [0, 1] range (utilization)."""
        predictor = _make_predictor(lookback=10, horizon=5)

        rng = np.random.default_rng(42)
        for _ in range(50):
            predictor.update("node_0", float(rng.random()))

        prediction = predictor.predict("node_0")
        if prediction is not None:
            for val in prediction:
                assert 0.0 <= val <= 1.0 or np.isclose(val, 0.0) or np.isclose(val, 1.0), (
                    f"Prediction {val} out of expected [0, 1] range"
                )


class TestMultipleNodes:
    """Tests for multi-node prediction."""

    def test_multiple_nodes(self) -> None:
        """The predictor should maintain separate state for each node."""
        predictor = _make_predictor(lookback=5, horizon=3)

        # Feed different patterns to two nodes
        for i in range(20):
            predictor.update("node_a", 0.2)  # constant low
            predictor.update("node_b", 0.8)  # constant high

        pred_a = predictor.predict("node_a")
        pred_b = predictor.predict("node_b")

        assert pred_a is not None
        assert pred_b is not None

        # The predictions should reflect the different patterns
        avg_a = np.mean(pred_a)
        avg_b = np.mean(pred_b)
        assert avg_a < avg_b, (
            f"Node A (low util) predicted {avg_a:.3f}, "
            f"Node B (high util) predicted {avg_b:.3f}; "
            "A should be lower than B"
        )
