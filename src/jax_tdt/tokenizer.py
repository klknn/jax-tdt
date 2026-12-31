"""SentencePiece subword tokenizer implementing `Tokenizer`."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import os
import pathlib
import tempfile

import sentencepiece as spm


class SentencePieceTokenizer:
    """SentencePiece BPE/Unigram tokenizer reserving ID 0 for TDT blank.

    SentencePiece piece IDs `0 .. sp_size - 1` are shifted by `+1` so that
    `blank_id == 0` never collides with `<unk>` or any subword piece.
    Satisfies `jax_tdt.protocols.Tokenizer`.
    """

    def __init__(self, model_path: str | os.PathLike[str]) -> None:
        self.model_path = pathlib.Path(model_path)
        self.blank_id = 0
        self._sp = spm.SentencePieceProcessor()
        loaded = self._sp.Load(str(self.model_path))
        if not loaded:
            raise RuntimeError(
                f"Failed to load SentencePiece model from {self.model_path}"
            )

    @property
    def vocab_size(self) -> int:
        # +1 because ID 0 is reserved for TDT blank
        return int(self._sp.GetPieceSize()) + 1

    def __getstate__(self) -> dict[str, object]:
        return {"model_path": str(self.model_path), "blank_id": self.blank_id}

    def __setstate__(self, state: dict[str, object]) -> None:
        self.model_path = pathlib.Path(str(state["model_path"]))
        self.blank_id = int(state["blank_id"])  # type: ignore[arg-type]
        self._sp = spm.SentencePieceProcessor()
        if not self._sp.Load(str(self.model_path)):
            raise RuntimeError(
                f"Failed to reload SentencePiece model from {self.model_path}"
            )

    def encode(self, text: str) -> list[int]:
        normalized = " ".join(text.strip().upper().split())
        piece_ids: list[int] = self._sp.EncodeAsIds(normalized)
        return [pid + 1 for pid in piece_ids]

    def decode(self, ids: Sequence[int]) -> str:
        sp_ids = [
            int(i) - 1
            for i in ids
            if int(i) != self.blank_id and 0 < int(i) < self.vocab_size
        ]
        return str(self._sp.DecodeIds(sp_ids))

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        model_prefix: str | os.PathLike[str],
        vocab_size: int = 512,
        model_type: str = "bpe",
        character_coverage: float = 1.0,
    ) -> SentencePieceTokenizer:
        """Train a SentencePiece model from normalized transcripts and load it.

        Note: `vocab_size` is the SentencePiece subword vocabulary size; the
        resulting tokenizer has `tokenizer.vocab_size == vocab_size + 1`
        including `blank_id = 0`.
        """
        prefix = pathlib.Path(model_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".txt", delete=False
        ) as tmp:
            tmp_path = pathlib.Path(tmp.name)
            for line in texts:
                norm = " ".join(line.strip().upper().split())
                if norm:
                    tmp.write(norm + "\n")

        try:
            spm.SentencePieceTrainer.Train(  # type: ignore[attr-defined]
                input=str(tmp_path),
                model_prefix=str(prefix),
                vocab_size=vocab_size,
                model_type=model_type,
                character_coverage=character_coverage,
                unk_id=0,
                bos_id=-1,
                eos_id=-1,
                pad_id=-1,
                input_sentence_size=2_000_000,
                shuffle_input_sentence=True,
                minloglevel=2,
            )
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

        return cls(prefix.with_suffix(".model"))
