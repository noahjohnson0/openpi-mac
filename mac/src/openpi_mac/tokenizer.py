"""PaliGemma tokenizer, pi0.5 prompt format.

Adapted from openpi/models/tokenizer.py (Apache-2.0). The sentencepiece model is the
public gs://big_vision/paligemma_tokenizer.model, so no gated Hugging Face repo is needed.
"""

import logging

import numpy as np
import sentencepiece

from openpi_mac.config import TOKENIZER_PATH


class PaligemmaTokenizer:
    def __init__(self, max_len: int = 200, path=TOKENIZER_PATH):
        self._max_len = max_len
        with open(path, "rb") as f:
            self._tokenizer = sentencepiece.SentencePieceProcessor(model_proto=f.read())

    def tokenize(self, prompt: str, state: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")
        if state is not None:
            # pi0.5: state is discretized into 256 bins and placed in the language prefix.
            discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
            state_str = " ".join(map(str, discretized_state))
            full_prompt = f"Task: {cleaned_text}, State: {state_str};\nAction: "
            tokens = self._tokenizer.encode(full_prompt, add_bos=True)
        else:
            tokens = self._tokenizer.encode(cleaned_text, add_bos=True) + self._tokenizer.encode("\n")
        n = len(tokens)
        if n < self._max_len:
            mask = [True] * n + [False] * (self._max_len - n)
            tokens = tokens + [0] * (self._max_len - n)
        else:
            if n > self._max_len:
                logging.warning("Token length %d exceeds max length %d, truncating.", n, self._max_len)
            tokens = tokens[: self._max_len]
            mask = [True] * self._max_len
        return np.asarray(tokens), np.asarray(mask)
