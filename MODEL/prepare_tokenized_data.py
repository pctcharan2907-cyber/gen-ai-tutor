"""Tokenize the training corpus for the embedding and MLM lessons."""

import json
import os
from pathlib import Path

from tokenizers import Tokenizer

PROJECT_DIR = Path(__file__).resolve().parents[1]
TRAIN_FILE = PROJECT_DIR / "MODEL" / "DATA" / "train.jsonl"
TOKENIZER_FILE = PROJECT_DIR / "MODEL" / "TOKENIZATION" / "output" / "bpe_tokenizer.json"
OUTPUT_FILE = PROJECT_DIR / "MODEL" / "TOKENIZATION" / "output" / "tokenized_data.jsonl"

# 0 means tokenize all stories. Set TOKENIZATION_MAX_STORIES to a positive
# number only when you intentionally want a small demo sample.
MAX_STORIES = int(os.getenv("TOKENIZATION_MAX_STORIES", "0"))


def main():
    if not TRAIN_FILE.is_file():
        raise FileNotFoundError(f"Training data not found: {TRAIN_FILE}")
    if not TOKENIZER_FILE.is_file():
        raise FileNotFoundError(f"Trained tokenizer not found: {TOKENIZER_FILE}")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    stories_written = 0

    with TRAIN_FILE.open("r", encoding="utf-8") as source, \
            OUTPUT_FILE.open("w", encoding="utf-8") as destination:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get("text", "") if isinstance(record, dict) else ""
            if not isinstance(text, str) or not text.strip():
                continue

            encoding = tokenizer.encode(text)
            destination.write(json.dumps(
                {"tokens": encoding.tokens, "token_ids": encoding.ids},
                ensure_ascii=False,
            ) + "\n")
            stories_written += 1
            if MAX_STORIES > 0 and stories_written >= MAX_STORIES:
                break

    if stories_written == 0:
        raise ValueError(f"No usable stories found in {TRAIN_FILE}")
    print("Tokenization completed.")
    print("Stories processed:", stories_written)
    print("Saved tokenized data to:", OUTPUT_FILE.resolve())


if __name__ == "__main__":
    main()
