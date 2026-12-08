"""Dataset and collator for masked-language-model pretraining."""

import json
import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset


class MLMDataset(Dataset):
    """Read tokenized JSONL records lazily and apply BERT-style MLM masking."""

    def __init__(
        self,
        data_file,
        tokenizer,
        max_seq_len=256,
        mask_probability=0.15,
        max_samples=None,
    ):
        if max_seq_len < 3:
            raise ValueError("max_seq_len must leave room for BOS, EOS, and a token.")
        if not 0.0 <= mask_probability <= 1.0:
            raise ValueError("mask_probability must be between 0 and 1.")

        self.data_file = Path(data_file)
        if not self.data_file.is_file():
            raise FileNotFoundError(f"Tokenized data not found: {self.data_file}")

        if max_samples is not None and max_samples <= 0:
            max_samples = None

        self.max_seq_len = max_seq_len
        self.mask_probability = mask_probability
        self.pad_id = tokenizer.token_to_id("[PAD]")
        self.unk_id = tokenizer.token_to_id("[UNK]")
        self.bos_id = tokenizer.token_to_id("[BOS]")
        self.eos_id = tokenizer.token_to_id("[EOS]")
        self.mask_id = tokenizer.token_to_id("[MASK]")
        special_ids = (self.pad_id, self.unk_id, self.bos_id, self.eos_id, self.mask_id)
        if any(token_id is None for token_id in special_ids):
            raise ValueError("Tokenizer must contain [PAD], [UNK], [BOS], [EOS], and [MASK].")

        self.special_token_ids = set(special_ids)
        self.regular_token_ids = [
            token_id
            for token_id in range(tokenizer.get_vocab_size())
            if token_id not in self.special_token_ids
        ]
        if not self.regular_token_ids:
            raise ValueError("Tokenizer has no regular tokens for random MLM replacement.")

        self.offsets = []
        with self.data_file.open("rb") as data:
            while True:
                offset = data.tell()
                line = data.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)
                    if max_samples is not None and len(self.offsets) >= max_samples:
                        break

        if not self.offsets:
            raise ValueError(f"No JSONL records found in {self.data_file}")

        self._stream = None
        self._stream_pid = None
        print(f"Tokenized stories indexed: {len(self.offsets)} from {self.data_file.name}")

    def __len__(self):
        return len(self.offsets)

    def _read_record(self, index):
        process_id = os.getpid()
        if self._stream is None or self._stream_pid != process_id:
            if self._stream is not None:
                self._stream.close()
            self._stream = self.data_file.open("rb")
            self._stream_pid = process_id

        self._stream.seek(self.offsets[index])
        record = json.loads(self._stream.readline().decode("utf-8"))
        token_ids = record.get("token_ids") if isinstance(record, dict) else None
        if not isinstance(token_ids, list) or not all(isinstance(item, int) for item in token_ids):
            raise ValueError(f"Record {index + 1} must contain a list of integer token_ids.")
        return token_ids

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_stream"] = None
        state["_stream_pid"] = None
        return state

    def __getitem__(self, index):
        token_ids = self._read_record(index)[: self.max_seq_len - 2]
        token_ids = [self.bos_id, *token_ids, self.eos_id]
        input_ids = token_ids.copy()
        labels = [-100] * len(token_ids)
        candidates = [
            position
            for position, token_id in enumerate(token_ids)
            if token_id not in self.special_token_ids
        ]

        if candidates and self.mask_probability > 0:
            count = min(len(candidates), max(1, round(len(candidates) * self.mask_probability)))
            for position in random.sample(candidates, count):
                original_token = token_ids[position]
                labels[position] = original_token
                choice = random.random()
                if choice < 0.80:
                    input_ids[position] = self.mask_id
                elif choice < 0.90:
                    input_ids[position] = random.choice(self.regular_token_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class MLMCollator:
    """Pad a batch and build an attention mask for real tokens."""

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        if not batch:
            raise ValueError("Cannot collate an empty batch.")
        max_len = max(item["input_ids"].numel() for item in batch)
        batch_size = len(batch)
        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

        for row, item in enumerate(batch):
            length = item["input_ids"].numel()
            input_ids[row, :length] = item["input_ids"]
            labels[row, :length] = item["labels"]
            attention_mask[row, :length] = 1

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }

