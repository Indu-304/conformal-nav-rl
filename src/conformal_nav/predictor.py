"""Short-horizon trajectory predictors: constant-velocity baseline and a small GRU."""

import numpy as np
import torch
from torch import nn

SCALE = 10.0  # metres / m/s; keeps network inputs and outputs around unit scale
MIN_ERROR_SCALE = 0.05  # m; keeps normalized conformal scores finite for near-certain forecasts


class TrajectoryGRU(nn.Module):
    """Encodes a vehicle's recent motion and regresses its future positions (own frame)."""

    def __init__(self, n_future: int, hidden: int = 64):
        super().__init__()
        self.n_future = n_future
        self.gru = nn.GRU(input_size=4, hidden_size=hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_future * 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x / SCALE)
        return self.head(h[-1]).view(-1, self.n_future, 2) * SCALE

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        return self(torch.as_tensor(x, dtype=torch.float32)).numpy()


class ErrorScaleGRU(TrajectoryGRU):
    """Predicts how wrong the mean forecast is likely to be: the expected absolute
    along/cross-track error per horizon, (N, F, 2). Normalizes conformal scores per vehicle."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x / SCALE)
        raw = self.head(h[-1]).view(-1, self.n_future, 2)
        return nn.functional.softplus(raw) + MIN_ERROR_SCALE


def constant_velocity(x: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Extrapolate the current velocity. x: (N, H, 4) -> (N, F, 2)."""
    return x[:, -1, None, 2:4] * times[None, :, None]


def train_gru(x: np.ndarray, y: np.ndarray, pcfg: dict) -> TrajectoryGRU:
    tcfg = pcfg["train"]
    torch.manual_seed(tcfg["seed"])
    rng = np.random.default_rng(tcfg["seed"])
    idx = rng.permutation(len(x))
    n_val = int(len(x) * tcfg["val_fraction"])
    val, tr = idx[:n_val], idx[n_val:]

    xt, yt = torch.as_tensor(x[tr]), torch.as_tensor(y[tr])
    xv, yv = torch.as_tensor(x[val]), torch.as_tensor(y[val])
    model = TrajectoryGRU(n_future=y.shape[1], hidden=pcfg["model"]["hidden"])
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])

    for epoch in range(tcfg["epochs"]):
        model.train()
        perm = torch.randperm(len(xt))
        for start in range(0, len(xt), tcfg["batch_size"]):
            b = perm[start : start + tcfg["batch_size"]]
            # Mean Euclidean displacement: the same quantity we evaluate and calibrate.
            loss = torch.linalg.norm(model(xt[b]) - yt[b], dim=-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_err = torch.linalg.norm(model(xv) - yv, dim=-1).mean().item()
        print(f"epoch {epoch + 1:>2}/{tcfg['epochs']}  val ADE {val_err:.3f} m", flush=True)
    return model


def train_error_scale(x: np.ndarray, abs_err: np.ndarray, pcfg: dict) -> ErrorScaleGRU:
    """Fit the error-scale model to the mean model's absolute errors (N, F, 2).

    Laplace negative log-likelihood |e|/b + log b is minimized at b = E|e|, the expected error.
    """
    tcfg = pcfg["train"]
    torch.manual_seed(tcfg["seed"])
    xt, et = torch.as_tensor(x), torch.as_tensor(abs_err, dtype=torch.float32)
    model = ErrorScaleGRU(n_future=abs_err.shape[1], hidden=pcfg["model"]["hidden"])
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    for epoch in range(tcfg["epochs"]):
        model.train()
        perm = torch.randperm(len(xt))
        for start in range(0, len(xt), tcfg["batch_size"]):
            b = perm[start : start + tcfg["batch_size"]]
            scale = model(xt[b])
            loss = (et[b] / scale + torch.log(scale)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {epoch + 1:>2}/{tcfg['epochs']}  Laplace NLL {loss.item():.3f}", flush=True)
    return model


def displacement_errors(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Euclidean error per sample and horizon: (N, F)."""
    return np.linalg.norm(pred - y, axis=-1)


def axis_errors(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Absolute along-track (x) and cross-track (y) error in the vehicle's frame: (N, F, 2)."""
    return np.abs(pred - y)


def save_predictor(model: TrajectoryGRU, path) -> None:
    torch.save({"state_dict": model.state_dict(), "n_future": model.n_future,
                "hidden": model.gru.hidden_size, "kind": type(model).__name__}, path)


def load_predictor(path) -> TrajectoryGRU:
    ckpt = torch.load(path, map_location="cpu")
    cls = ErrorScaleGRU if ckpt.get("kind") == "ErrorScaleGRU" else TrajectoryGRU
    model = cls(n_future=ckpt["n_future"], hidden=ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
