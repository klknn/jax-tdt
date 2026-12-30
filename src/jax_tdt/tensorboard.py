"""Lightweight TensorBoard logging helper for TDT training and evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


class TensorBoardLogger:
    """Thin wrapper around `tensorboardX.SummaryWriter` with graceful fallback."""

    def __init__(self, log_dir: str | os.PathLike[str] | None) -> None:
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self._writer: Any = None
        if self.log_dir is not None:
            try:
                from tensorboardX import SummaryWriter  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "tensorboardX is required for TensorBoard logging. "
                    "Install with: pip install tensorboard tensorboardX"
                ) from exc
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._writer = SummaryWriter(logdir=str(self.log_dir))

    @property
    def enabled(self) -> bool:
        return self._writer is not None

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        if self._writer is not None:
            self._writer.add_scalar(tag, float(value), int(step))

    def add_text(self, tag: str, text: str, step: int) -> None:
        if self._writer is not None:
            self._writer.add_text(tag, text, int(step))

    def log_train_step(
        self,
        step: int,
        loss: float,
        grad_norm: float,
        lr: float,
    ) -> None:
        self.add_scalar("train/loss", loss, step)
        self.add_scalar("train/grad_norm", grad_norm, step)
        self.add_scalar("train/lr", lr, step)

    def log_epoch(
        self,
        step: int,
        epoch: int,
        epoch_sec: float,
        train_loss: float,
        grad_norm: float,
        lr: float,
        dev_cer_pct: float | None = None,
        dev_wer_pct: float | None = None,
        frames_per_step: float | None = None,
        duration_distribution: dict[str, float] | None = None,
    ) -> None:
        self.add_scalar("epoch/number", float(epoch), step)
        self.add_scalar("epoch/duration_sec", epoch_sec, step)
        self.add_scalar("epoch/train_loss", train_loss, step)
        self.add_scalar("epoch/grad_norm", grad_norm, step)
        self.add_scalar("epoch/lr", lr, step)

        if dev_cer_pct is not None:
            self.add_scalar("eval/dev_cer_pct", dev_cer_pct, step)
        if dev_wer_pct is not None:
            self.add_scalar("eval/dev_wer_pct", dev_wer_pct, step)
        if frames_per_step is not None:
            self.add_scalar("eval/frames_per_step", frames_per_step, step)
        if duration_distribution is not None:
            for dur_key, frac in duration_distribution.items():
                self.add_scalar(
                    f"eval/dur_{dur_key}_pct", float(frac) * 100.0, step
                )
        self.flush()

    def log_split_eval(
        self,
        step: int,
        split: str,
        greedy: dict[str, Any] | None = None,
        beam: dict[str, Any] | None = None,
    ) -> None:
        prefix = f"test/{split}"
        if greedy is not None:
            if "cer_pct" in greedy:
                self.add_scalar(
                    f"{prefix}_greedy_cer_pct", float(greedy["cer_pct"]), step
                )
            if "wer_pct" in greedy:
                self.add_scalar(
                    f"{prefix}_greedy_wer_pct", float(greedy["wer_pct"]), step
                )
            if "frames_per_step" in greedy:
                self.add_scalar(
                    f"{prefix}_frames_per_step",
                    float(greedy["frames_per_step"]),
                    step,
                )
            if "rtf" in greedy:
                self.add_scalar(
                    f"{prefix}_greedy_rtf", float(greedy["rtf"]), step
                )
        if beam is not None:
            if "cer_pct" in beam:
                self.add_scalar(
                    f"{prefix}_beam_cer_pct", float(beam["cer_pct"]), step
                )
            if "wer_pct" in beam:
                self.add_scalar(
                    f"{prefix}_beam_wer_pct", float(beam["wer_pct"]), step
                )
            if "rtf" in beam:
                self.add_scalar(f"{prefix}_beam_rtf", float(beam["rtf"]), step)
        self.flush()

    def flush(self) -> None:
        if self._writer is not None:
            self._writer.flush()

    def close(self) -> None:
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None
