"""Tail history.jsonl and live training logs into TensorBoard event files in real time."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

from jax_tdt.tensorboard import TensorBoardLogger

_UPD_RE = re.compile(
    r"\[Epoch\s+(?P<epoch>\d+)\s*\|\s*upd\s+(?P<upd>\d+)/(?P<total>\d+)\s*\|\s*"
    r"(?P<sec>[0-9.]+)s\]\s*lr=\s*(?P<lr>[0-9.eE+-]+)\s*\|\s*loss=\s*(?P<loss>[0-9.eE+-]+)"
    r"\s*\|\s*gnorm=\s*(?P<gnorm>[0-9.eE+-]+)"
)


def sync_once(
    logger: TensorBoardLogger,
    history_path: Path,
    log_path: Path | None,
    seen_epochs: set[int],
    seen_updates: set[int],
) -> int:
    """Ingest any newly written lines from training stdout log and history.jsonl."""
    added = 0

    if log_path is not None and log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            m = _UPD_RE.search(line)
            if not m:
                continue
            upd = int(m.group("upd"))
            if upd in seen_updates:
                continue
            logger.log_train_step(
                step=upd,
                loss=float(m.group("loss")),
                grad_norm=float(m.group("gnorm")),
                lr=float(m.group("lr")),
            )
            seen_updates.add(upd)
            added += 1

    if history_path.exists():
        for raw in history_path.read_text(
            encoding="utf-8", errors="ignore"
        ).splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            ep = int(entry["epoch"])
            if ep in seen_epochs:
                continue
            step = int(entry.get("global_update", ep))
            logger.log_epoch(
                step=step,
                epoch=ep,
                epoch_sec=float(entry.get("epoch_sec", 0.0)),
                train_loss=float(entry.get("train_loss", 0.0)),
                grad_norm=float(entry.get("grad_norm", 0.0)),
                lr=float(entry.get("lr", 0.0)),
                dev_cer_pct=(
                    float(entry["dev_greedy_cer"])
                    if "dev_greedy_cer" in entry
                    else None
                ),
                dev_wer_pct=(
                    float(entry["dev_greedy_wer"])
                    if "dev_greedy_wer" in entry
                    else None
                ),
                frames_per_step=(
                    float(entry["frames_per_step"])
                    if "frames_per_step" in entry
                    else None
                ),
                duration_distribution=entry.get("duration_distribution"),
            )
            seen_epochs.add(ep)
            added += 1

    if added > 0:
        logger.flush()
    return added


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuously mirror history.jsonl & stdout training logs to TensorBoard"
    )
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--tb-dir", type=str, default=None)
    parser.add_argument("--log-file", type=str, default=None)
    parser.add_argument("--poll-sec", type=float, default=5.0)
    parser.add_argument("--once", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    tb_dir = Path(args.tb_dir) if args.tb_dir is not None else (run_dir / "tb")
    history_path = run_dir / "history.jsonl"
    log_path = Path(args.log_file) if args.log_file is not None else None

    logger = TensorBoardLogger(tb_dir)
    seen_epochs: set[int] = set()
    seen_updates: set[int] = set()

    print(
        f"Syncing {history_path} (and log={log_path}) -> {tb_dir} every {args.poll_sec}s",
        flush=True,
    )
    try:
        while True:
            n = sync_once(
                logger, history_path, log_path, seen_epochs, seen_updates
            )
            if n > 0:
                print(
                    f"Logged {n} new points (updates={len(seen_updates)}, epochs={len(seen_epochs)})",
                    flush=True,
                )
            if args.once:
                break
            time.sleep(args.poll_sec)
    finally:
        logger.close()


if __name__ == "__main__":
    main()
