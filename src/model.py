"""MS-TCT-Condition network and the small interface the rest of the code depends on."""

import json
import pickle
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.data import Preprocessor


@dataclass
class PipelineConfig:
    window_size: int = 50
    rul_threshold: int = 100
    n_clusters: int = 6
    batch_size: int = 128
    epochs: int = 35
    lr: float = 1e-3
    weight_decay: float = 1e-4
    val_split: float = 0.2
    random_state: int = 42
    # transformer
    d_model: int = 64
    nhead: int = 4
    num_tf_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.2
    # condition embedding
    cond_emb_dim: int = 16


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class MultiScaleCNN(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.conv3 = nn.Conv1d(input_size, 32, 3, padding=1)
        self.conv5 = nn.Conv1d(input_size, 32, 5, padding=2)
        self.conv7 = nn.Conv1d(input_size, 32, 7, padding=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                torch.relu(self.conv3(x)),
                torch.relu(self.conv5(x)),
                torch.relu(self.conv7(x)),
            ],
            dim=1,
        )


class SEBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // 8)
        self.fc2 = nn.Linear(channels // 8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        y = x.mean(dim=2)
        y = torch.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y))
        return x * y.unsqueeze(2)


class ResidualTCN(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=2, dilation=2)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=4, dilation=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        return x + residual


class MS_TCT_Condition(nn.Module):
    """Multi-Scale CNN + TCN + Transformer with operating-condition conditioning."""

    def __init__(self, input_size: int, cfg: PipelineConfig):
        super().__init__()
        self.mscnn = MultiScaleCNN(input_size)
        self.se = SEBlock(96)
        self.tcn = ResidualTCN(96)
        self.reduce = nn.Conv1d(96, cfg.d_model, 1)

        self.pos_enc = PositionalEncoding(cfg.d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            batch_first=True,
            dropout=cfg.dropout,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_tf_layers)

        self.cond_emb = nn.Embedding(cfg.n_clusters, cfg.cond_emb_dim)
        self.attn_pool = nn.Linear(cfg.d_model, 1)
        self.fc = nn.Linear(cfg.d_model + cfg.cond_emb_dim, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)  # (B, F, T)
        x = self.mscnn(x)  # (B, 96, T)
        x = self.se(x)
        x = self.tcn(x)
        x = self.reduce(x)  # (B, 64, T)

        x = x.permute(0, 2, 1)  # (B, T, 64)
        x = self.pos_enc(x)
        x = self.transformer(x)

        attn = torch.softmax(self.attn_pool(x), dim=1)
        x = torch.sum(attn * x, dim=1)  # (B, 64)

        cond_emb = self.cond_emb(cond)  # (B, 16)
        x = torch.cat([x, cond_emb], dim=1)
        return self.fc(x).squeeze(-1)


class RULModel(ABC):
    """What every RUL model must offer, whatever framework it is built with."""

    @abstractmethod
    def load(self, path: str) -> None:
        """Read weights and preprocessing from a folder."""

    @abstractmethod
    def predict(self, windows: np.ndarray) -> np.ndarray:
        """Raw, unscaled windows (n, time, 24) -> n RUL values in cycles."""


class TorchRULModel(RULModel):
    """MS-TCT-Condition plus its preprocessor, saved and loaded as one folder."""

    def __init__(
        self,
        net: MS_TCT_Condition | None = None,
        prep: Preprocessor | None = None,
        cfg: PipelineConfig | None = None,
    ):
        self.net, self.prep, self.cfg = net, prep, cfg

    def save(self, path: str) -> None:
        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "model.pt")
        (folder / "preprocessor.pkl").write_bytes(pickle.dumps(self.prep))
        (folder / "config.json").write_text(json.dumps(asdict(self.cfg), indent=2))

    def load(self, path: str) -> None:
        folder = Path(path)
        self.cfg = PipelineConfig(**json.loads((folder / "config.json").read_text()))
        self.prep = pickle.loads((folder / "preprocessor.pkl").read_bytes())
        self.net = load_model(folder / "model.pt", 24, self.cfg, torch.device("cpu"))

    def predict(self, windows: np.ndarray) -> np.ndarray:
        x, condition = self.prep.transform_windows(np.asarray(windows, dtype=float))
        self.net.eval()  # switch dropout off
        batches = zip(
            torch.tensor(x, dtype=torch.float32).split(512),
            torch.tensor(condition, dtype=torch.long).split(512),
            strict=True,
        )
        with torch.no_grad():
            rul = torch.cat([self.net(xb, cb) for xb, cb in batches])
        return rul.clamp(min=0).numpy()  # RUL can't be negative


def load_model(
    path: str | Path, input_size: int, cfg: PipelineConfig, device: torch.device
) -> MS_TCT_Condition:
    net = MS_TCT_Condition(input_size, cfg)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return net.to(device).eval()
