"""Generic training loop shared by reconstruction, segmentation and refinement models.

Features: AdamW, linear warm-up + cosine decay, mixed precision (CUDA), gradient clipping,
optional exponential moving average (EMA) of the weights (validated, checkpointed and evaluated instead
of the raw weights; Polyak averaging smooths epoch-to-epoch noise on small validation sets),
early stopping on a validation metric, best/latest checkpoints with full state (model, optimiser,
scheduler, scaler, RNG states, history) and exact resume, per-epoch CSV log.

The caller supplies:
  step_fn(model, batch, device) -> (loss tensor, dict of floats)          one training batch
  validate_fn(model, loader, device) -> dict of floats                    must contain `monitor`
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


def _rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def _set_rng_state(s: dict) -> None:
    random.setstate(s["python"]); np.random.set_state(s["numpy"]); torch.set_rng_state(s["torch"].cpu())   # map_location moves saved tensors; RNG states must be CPU ByteTensors
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])


class Trainer:
    def __init__(self, model: torch.nn.Module, step_fn: Callable, validate_fn: Callable, out_dir: str | Path,
                 device: torch.device, lr: float = 3e-4, weight_decay: float = 1e-4, epochs: int = 50,
                 warmup_epochs: int = 2, patience: int = 10, monitor: str = "val_mae", mode: str = "min",
                 grad_clip: float = 1.0, amp: bool = True, meta: dict | None = None, ema_decay: float | None = None):
        self.model, self.step_fn, self.validate_fn = model.to(device), step_fn, validate_fn
        self.device, self.epochs, self.patience = device, epochs, patience
        self.monitor, self.mode, self.grad_clip = monitor, mode, grad_clip
        self.out = Path(out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        def lr_lambda(e: int) -> float:
            if e < warmup_epochs:
                return (e + 1) / warmup_epochs
            p = (e - warmup_epochs) / max(1, epochs - warmup_epochs)
            return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda)
        self.amp = amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.epoch, self.best, self.bad_epochs, self.history = 0, None, 0, []
        self.meta = meta or {}
        self.ema = None
        if ema_decay:
            from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
            self.ema = AveragedModel(self.model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay), use_buffers=True)

    @property
    def eval_model(self) -> torch.nn.Module:
        return self.ema.module if self.ema is not None else self.model

    # ------------------------------------------------------------------ checkpoints
    def _state(self) -> dict:
        return {"model": self.eval_model.state_dict(), "raw_model": self.model.state_dict(),
                "ema": self.ema.state_dict() if self.ema is not None else None, "optimizer": self.opt.state_dict(), "scheduler": self.sched.state_dict(),
                "scaler": self.scaler.state_dict(), "epoch": self.epoch, "best": self.best, "bad_epochs": self.bad_epochs,
                "history": self.history, "rng": _rng_state(), "meta": self.meta,
                "model_config": getattr(self.model, "config", None)}

    def save(self, name: str) -> Path:
        p = self.out / f"{name}.pt"
        tmp = p.with_suffix(".tmp")
        torch.save(self._state(), tmp)
        tmp.replace(p)
        return p

    def resume(self, path: str | Path | None = None) -> bool:
        p = Path(path) if path else self.out / "latest.pt"
        if not p.exists():
            return False
        s = torch.load(p, map_location=self.device, weights_only=False)
        self.model.load_state_dict(s.get("raw_model", s["model"])); self.opt.load_state_dict(s["optimizer"])
        if self.ema is not None and s.get("ema") is not None:
            self.ema.load_state_dict(s["ema"])
        self.sched.load_state_dict(s["scheduler"]); self.scaler.load_state_dict(s["scaler"])
        self.epoch, self.best, self.bad_epochs, self.history = s["epoch"], s["best"], s["bad_epochs"], s["history"]
        _set_rng_state(s["rng"])
        print(f"resumed from {p} at epoch {self.epoch} (best {self.monitor} = {self.best})")
        return True

    def _better(self, v: float) -> bool:
        if self.best is None:
            return True
        return v < self.best if self.mode == "min" else v > self.best

    # ------------------------------------------------------------------ loop
    def fit(self, train_loader: DataLoader, val_loader: DataLoader, on_epoch_start: Callable | None = None) -> dict:
        while self.epoch < self.epochs:
            if self.bad_epochs >= self.patience:
                print(f"early stopping: no improvement in {self.patience} epochs")
                break
            if on_epoch_start:
                on_epoch_start(self.epoch)
            self.model.train()
            t0, logs, n = time.time(), {}, 0
            for batch in train_loader:
                self.opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                    loss, parts = self.step_fn(self.model, batch, self.device)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at epoch {self.epoch}")
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.opt)
                gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.opt); self.scaler.update()
                if self.ema is not None:
                    self.ema.update_parameters(self.model)
                for k, v in {"loss": float(loss.detach()), "grad_norm": float(gnorm), **parts}.items():
                    logs[k] = logs.get(k, 0.0) + v
                n += 1
            train_time = time.time() - t0
            lr = self.opt.param_groups[0]["lr"]
            self.sched.step()
            self.eval_model.eval()
            t1 = time.time()
            with torch.no_grad():
                val = self.validate_fn(self.eval_model, val_loader, self.device)
            rec = {"epoch": self.epoch + 1, "lr": lr, **{f"train_{k}": v / max(n, 1) for k, v in logs.items()},
                   **val, "train_time_s": round(train_time, 1), "val_time_s": round(time.time() - t1, 1)}
            self.epoch += 1
            improved = self._better(val[self.monitor])
            if improved:
                self.best, self.bad_epochs = val[self.monitor], 0
            else:
                self.bad_epochs += 1
            rec["best"] = self.best
            self.history.append(rec)
            if improved:
                self.save("best")
            self.save("latest")
            pd.DataFrame(self.history).to_csv(self.out / "history.csv", index=False)
            print(f"epoch {self.epoch:3d} lr {lr:.2e} loss {rec['train_loss']:.4f} "
                  + " ".join(f"{k} {v:.4f}" for k, v in val.items() if isinstance(v, float))
                  + f" [{train_time:.0f}s+{rec['val_time_s']:.0f}s]" + (" *" if improved else ""), flush=True)
        summary = {"epochs_run": self.epoch, "best": self.best, "monitor": self.monitor,
                   "total_train_time_s": round(sum(h["train_time_s"] for h in self.history), 1)}
        (self.out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def load_checkpoint_model(path: str | Path, build_fn: Callable, device: torch.device) -> tuple[torch.nn.Module, dict]:
    s = torch.load(path, map_location=device, weights_only=False)
    model = build_fn(**s["model_config"]).to(device)
    model.load_state_dict(s["model"])
    model.eval()
    return model, s
