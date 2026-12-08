"""Опциональный локальный cross-encoder на CPU через ONNX Runtime."""

from pathlib import Path
from threading import Lock
from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class OnnxReranker:
    def __init__(self, directory: Path, batch_size: int, max_tokens: int, threads: int):
        self.directory = directory
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.threads = threads
        self.lock = Lock()
        self.model = None

    def _load(self):
        import onnxruntime
        from tokenizers import Tokenizer

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        session = onnxruntime.InferenceSession(
            str(self.directory / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        tokenizer = Tokenizer.from_file(str(self.directory / "tokenizer.json"))
        padding_id = tokenizer.token_to_id("<pad>")
        if padding_id is None:
            raise ValueError("Для реранкера BGE требуется токен <pad>")
        tokenizer.enable_truncation(max_length=self.max_tokens)
        tokenizer.enable_padding(pad_id=padding_id, pad_token="<pad>")
        return session, tokenizer

    def score(self, query: str, passages: list[str]) -> list[float]:
        import numpy as np

        with self.lock:
            if self.model is None:
                self.model = self._load()
            session, tokenizer = self.model
            inputs = {item.name for item in session.get_inputs()}
            outputs = []
            for start in range(0, len(passages), self.batch_size):
                texts = passages[start : start + self.batch_size]
                pairs = [(query[:2000], text[:4000]) for text in texts]
                encoded = tokenizer.encode_batch(pairs)
                values = {
                    "input_ids": [item.ids for item in encoded],
                    "attention_mask": [item.attention_mask for item in encoded],
                    "token_type_ids": [item.type_ids for item in encoded],
                }
                batch = {name: np.asarray(values[name], dtype=np.int64) for name in inputs}
                logits = session.run(["logits"], batch)[0]
                if logits.shape not in {(len(pairs), 1), (len(pairs),)}:
                    raise ValueError("Модель реранкинга должна возвращать один логит на пару")
                outputs.extend(logits.ravel().tolist())
            return outputs
