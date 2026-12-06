"""A small PyTorch GRU for direct Nelson-Siegel factor forecasts."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from ..features import factor_sequences
from ..nelson_siegel import reconstruct_yields
from ..validation import forecasting_origins, split_of_origin


class GRUNetwork(nn.Module):
    """One recurrent layer followed by a linear prediction layer."""

    def __init__(self, hidden_size, dropout):
        super().__init__()
        self.gru = nn.GRU(input_size=3, hidden_size=hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 3)

    def forward(self, sequences):
        # The last hidden state summarizes the past 12 months.
        _, last_hidden = self.gru(sequences)
        return self.output(self.dropout(last_hidden[-1]))


class FactorGRU:
    """Train, evaluate, save and reload a GRU for the three factor changes."""

    def __init__(self, params):
        self.params = dict(params)
        self.network = None
        self.scaler_x = None
        self.scaler_y = None
        self.train_losses = []
        self.validation_losses = []
        self.best_epoch = None
        self.n_train = 0
        self.n_validation = 0
        self.purge_months = 0

    def fit(self, x, y, horizon):
        """Fit with a chronological internal validation and training-only scaling."""
        if x.ndim != 3 or x.shape[2] != 3 or y.shape != (len(x), 3):
            raise ValueError("Expected X=(samples, months, 3) and y=(samples, 3)")
        if len(x) < 60 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("GRU requires at least 60 complete observations")
        if horizon <= 0:
            raise ValueError("Forecast horizon must be positive")

        p = self.params
        torch.manual_seed(int(p["seed"]))
        torch.set_num_threads(2)  # Small CPU model: avoid excessive parallel threads.

        # Last 15%: internal validation. Drop h examples before it so training
        # targets cannot overlap the start of the internal validation period.
        n_validation = max(12, int(len(x) * 0.15))
        validation_start = len(x) - n_validation
        n_train = validation_start - horizon
        if n_train < 40:
            raise ValueError("Not enough observations after chronological split")

        # CRITICAL: fit both scalers on training samples only, never on validation.
        self.scaler_x = StandardScaler().fit(x[:n_train].reshape(-1, 3))
        self.scaler_y = StandardScaler().fit(y[:n_train])
        xx = self.scaler_x.transform(x.reshape(-1, 3)).reshape(x.shape).astype("float32")
        yy = self.scaler_y.transform(y).astype("float32")

        train_x, train_y = torch.from_numpy(xx[:n_train]), torch.from_numpy(yy[:n_train])
        val_x, val_y = torch.from_numpy(xx[validation_start:]), torch.from_numpy(yy[validation_start:])

        self.network = GRUNetwork(int(p["hidden_size"]), float(p["dropout"]))
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=float(p["learning_rate"]),
            weight_decay=float(p["weight_decay"]),
        )
        best_loss, best_weights, no_improvement = float("inf"), None, 0
        self.train_losses, self.validation_losses = [], []
        self.n_train, self.n_validation, self.purge_months = n_train, n_validation, horizon

        for epoch in range(int(p["max_epochs"])):
            self.network.train()

            # Each epoch passes through the training sequences in random batches.
            for batch in torch.randperm(n_train).split(int(p["batch_size"])):
                optimizer.zero_grad()
                loss = nn.functional.mse_loss(self.network(train_x[batch]), train_y[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                optimizer.step()

            # Dropout is disabled for a comparable loss measurement each epoch.
            self.network.eval()
            with torch.no_grad():
                train_loss = nn.functional.mse_loss(self.network(train_x), train_y).item()
                val_loss = nn.functional.mse_loss(self.network(val_x), val_y).item()

            self.train_losses.append(train_loss)
            self.validation_losses.append(val_loss)

            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_weights = copy.deepcopy(self.network.state_dict())
                self.best_epoch = epoch + 1
                no_improvement = 0
            else:
                no_improvement += 1
                if no_improvement >= int(p["patience"]):
                    break  # Early stopping protects against overfitting.

        self.network.load_state_dict(best_weights)
        self.network.eval()
        return self

    def predict_change(self, sequence):
        """Predict the 3 factor changes from the most recent monthly sequence."""
        sequence = np.asarray(sequence, dtype=float)
        if sequence.shape != (int(self.params["sequence_length"]), 3):
            raise ValueError("Incorrect GRU sequence dimensions")
        if self.network is None or self.scaler_x is None:
            raise RuntimeError("Train or reload the GRU before predicting")

        scaled = self.scaler_x.transform(sequence).astype("float32")
        with torch.no_grad():
            prediction = self.network(torch.from_numpy(scaled[None, ...])).numpy()
        return self.scaler_y.inverse_transform(prediction)[0]

    def architecture(self):
        """Return the real network dimensions and number of learned parameters."""
        network = self.network or GRUNetwork(
            int(self.params["hidden_size"]), float(self.params["dropout"])
        )
        return {
            "input_factors": 3,
            "sequence_length_months": int(self.params["sequence_length"]),
            "gru_layers": 1,
            "hidden_units": int(self.params["hidden_size"]),
            "dropout": float(self.params["dropout"]),
            "output_factors": 3,
            "trainable_parameters": sum(p.numel() for p in network.parameters()),
            "max_epochs": int(self.params["max_epochs"]),
            "epochs_run": len(self.train_losses),
            "best_epoch": self.best_epoch,
            "train_sequences": self.n_train,
            "internal_validation_sequences": self.n_validation,
            "purge_months": self.purge_months,
        }

    def save_checkpoint(self, path, horizon, trained_asof):
        """Save trained weights AND both scalers for identical later predictions."""
        if self.network is None or self.scaler_x is None or self.scaler_y is None:
            raise RuntimeError("Train the GRU before saving")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "params": self.params,
            "state_dict": self.network.state_dict(),
            "scaler_x_mean": self.scaler_x.mean_.tolist(),
            "scaler_x_scale": self.scaler_x.scale_.tolist(),
            "scaler_y_mean": self.scaler_y.mean_.tolist(),
            "scaler_y_scale": self.scaler_y.scale_.tolist(),
            "train_losses": self.train_losses,
            "validation_losses": self.validation_losses,
            "best_epoch": self.best_epoch,
            "n_train": self.n_train,
            "n_validation": self.n_validation,
            "purge_months": self.purge_months,
            "horizon": int(horizon),
            "trained_asof": str(trained_asof),
        }, path)
        return path

    @classmethod
    def load_checkpoint(cls, path):
        """Reload weights and scaling without fitting the model again."""
        saved = torch.load(Path(path), map_location="cpu", weights_only=True)
        result = cls(saved["params"])
        result.network = GRUNetwork(
            int(result.params["hidden_size"]), float(result.params["dropout"])
        )
        result.network.load_state_dict(saved["state_dict"])
        result.network.eval()

        # Only the parameters of already-fitted StandardScalers are restored.
        result.scaler_x = StandardScaler()
        result.scaler_y = StandardScaler()
        for scaler, prefix in [(result.scaler_x, "scaler_x"), (result.scaler_y, "scaler_y")]:
            scaler.mean_ = np.asarray(saved[f"{prefix}_mean"], dtype=float)
            scaler.scale_ = np.asarray(saved[f"{prefix}_scale"], dtype=float)
            scaler.var_ = scaler.scale_ ** 2
            scaler.n_features_in_ = 3

        result.train_losses = list(saved["train_losses"])
        result.validation_losses = list(saved["validation_losses"])
        result.best_epoch = saved["best_epoch"]
        result.n_train = saved["n_train"]
        result.n_validation = saved["n_validation"]
        result.purge_months = saved["purge_months"]
        return result


def gru_forecasts(monthly, factors, horizons, maturities, decay, train_end,
                  validation_end, params, refit_every, split="validation"):
    """Make rolling 3/6-month GRU forecasts without using future observations."""
    if not monthly.index.equals(factors.index):
        raise ValueError("Monthly yields and Nelson-Siegel factors must align")
    if refit_every <= 0:
        raise ValueError("Refit frequency must be positive")

    rows = []
    sequence_length = int(params["sequence_length"])
    for horizon in horizons:
        origins = [
            origin for origin in forecasting_origins(
                monthly.index, horizon, train_end, validation_end
            )
            if split is None or split_of_origin(origin, train_end, validation_end) == split
        ]

        model = None
        for number, origin in enumerate(origins):
            if model is None or number % refit_every == 0:
                # At t, all training examples s must satisfy s+h <= t.
                x_train, y_train, _ = factor_sequences(
                    factors, horizon, origin, sequence_length
                )
                model = FactorGRU(params).fit(x_train, y_train, horizon)

            recent = factors.loc[:origin].tail(sequence_length).to_numpy(dtype=float)
            predicted_change = model.predict_change(recent)
            future_factors = factors.loc[origin].to_numpy() + predicted_change
            curve = reconstruct_yields(future_factors, maturities, decay)
            actual = monthly.loc[origin + horizon]

            for tenor, predicted_yield in zip(monthly.columns, curve):
                rows.append({
                    "model": "GRU-NS",
                    "split": split_of_origin(origin, train_end, validation_end),
                    "horizon": horizon,
                    "origin": origin,
                    "target_month": origin + horizon,
                    "tenor": tenor,
                    "prediction": float(predicted_yield),
                    "actual": float(actual[tenor]),
                })

    return pd.DataFrame(rows)
