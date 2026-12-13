r"""One training loop for every model (ViT and heads).

* loss: cross-entropy on 2 logits;
* optimiser: AdamW. Weight decay is applied to weight matrices only - never to
  biases, LayerNorm parameters, embeddings or RBS angles (decaying an angle has no
  geometric meaning: it pulls the circuit towards the identity);
* model selection: the epoch with the best validation criterion (``loss`` =
  validation cross-entropy, or ``auc``) is restored at the end; training stops
  after ``patience`` epochs without improvement;
* the test set is never seen here.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

__all__ = ["FitConfig", "FitResult", "fit", "predict_proba", "seed_everything"]


@dataclass
class FitConfig:
    """Optimisation settings (defaults: the article's AdamW settings)."""

    lr: float = 3e-4
    weight_decay: float = 0.01
    eps: float = 1e-8
    batch_size: int = 16
    max_epochs: int = 50
    patience: int = 10
    select_on: str = "loss"          # "loss", "auc" or "accuracy": which epoch is kept
    grad_clip: float | None = None
    seed: int = 0
    optimizer: str = "adamw"         # "adamw" (decoupled decay, none on biases/norms) or "adam" (L2 on all)
    scheduler: str | None = None     # None or "plateau": halve the rate after 5 epochs without a lower val loss
    warmup: int = 0                  # epochs before the early-stopping counter starts
    stop_on: str = "select"          # "select" (same metric as select_on) or "loss"

    @classmethod
    def from_dict(cls, d: dict | None) -> "FitConfig":
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class FitResult:
    best_epoch: int
    best_score: float
    epochs_run: int
    seconds: float
    history: list = field(default_factory=list)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    import random

    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _param_groups(model: nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_matrix = p.ndim >= 2 and not name.endswith(("pos", "cls"))
        (decay if is_matrix else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor, device="cpu", batch_size: int = 256) -> np.ndarray:
    """P(class 1) for every row of ``x`` (model in eval mode)."""
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        logits = model(x[i:i + batch_size].to(device))
        out.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
    return torch.cat(out).numpy()


def _val_scores(model, xv, yv, device) -> dict:
    """Validation scores, each oriented so that higher is better."""
    p = predict_proba(model, xv, device)
    yv_np = yv.cpu().numpy()
    eps = 1e-7
    loss = -np.mean(yv_np * np.log(p + eps) + (1 - yv_np) * np.log(1 - p + eps))
    return {"loss": -float(loss), "accuracy": float(np.mean((p > 0.5) == yv_np)),
            "auc": float(roc_auc_score(yv_np, p)) if len(np.unique(yv_np)) > 1 else 0.5}


def _val_score(model, xv, yv, device, select_on) -> float:
    return _val_scores(model, xv, yv, device)[select_on]


def fit(model: nn.Module, x_train: torch.Tensor, y_train: torch.Tensor, x_val: torch.Tensor,
        y_val: torch.Tensor, cfg: FitConfig, device="cpu") -> FitResult:
    """Train ``model`` in place with early stopping on the validation set.

    The kept weights are those of the epoch with the best ``select_on`` score. Training
    stops when the ``stop_on`` score has not improved for ``patience`` epochs, counted
    after the first ``warmup`` epochs.
    """
    seed_everything(cfg.seed)
    model.to(device)
    if cfg.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=cfg.eps, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == "adamw":
        opt = torch.optim.AdamW(_param_groups(model, cfg.weight_decay), lr=cfg.lr, eps=cfg.eps)
    else:
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
             if cfg.scheduler == "plateau" else None)
    if cfg.scheduler not in (None, "plateau"):
        raise ValueError(f"unknown scheduler {cfg.scheduler!r}")
    stop_key = cfg.select_on if cfg.stop_on == "select" else cfg.stop_on
    loss_fn = nn.CrossEntropyLoss()
    n = len(x_train)
    gen = torch.Generator().manual_seed(cfg.seed)
    best, best_state, best_epoch, wait, history = -math.inf, None, 0, 0, []
    best_stop = -math.inf
    start = time.perf_counter()
    epoch = 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            if len(idx) < 2 and n > 2:
                continue
            xb, yb = x_train[idx].to(device), y_train[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total += loss.item() * len(idx)
        scores = _val_scores(model, x_val, y_val, device)
        score = scores[cfg.select_on]
        history.append({"epoch": epoch, "train_loss": total / n, "val_score": score, **{f"val_{k}": v for k, v in scores.items()}})
        if sched is not None:
            sched.step(-scores["loss"])
        if score > best + 1e-9:
            best, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        if scores[stop_key] > best_stop + 1e-9:
            best_stop, wait = scores[stop_key], 0
        elif epoch > cfg.warmup:
            wait += 1
            if wait >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return FitResult(best_epoch, float(best), epoch, time.perf_counter() - start, history)
