import json
from pathlib import Path

from tokenizers import Tokenizer


TRAIN_FILE = Path("MODEL/DATA/train.jsonl")
TOKENIZER_FILE = Path("MODEL/TOKENIZATION/output/bpe_tokenizer.json")
OUTPUT_FILE = Path("MODEL/TOKENIZATION/output/tokenized_data.jsonl")

# Start with a small sample so the embedding demo stays manageable.
MAX_STORIES = 100


def main():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"Training data not found: {TRAIN_FILE}")

    if not TOKENIZER_FILE.exists():
        raise FileNotFoundError(f"Trained tokenizer not found: {TOKENIZER_FILE}")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    stories_written = 0

    with TRAIN_FILE.open("r", encoding="utf-8") as input_file, \
            OUTPUT_FILE.open("w", encoding="utf-8") as output_file:

        for line in input_file:
            if not line.strip():
                continue

            record = json.loads(line)
            text = record.get("text", "")

            if not text.strip():
                continue

            encoding = tokenizer.encode(text)

            tokenized_record = {
                "tokens": encoding.tokens,
                "token_ids": encoding.ids,
            }

            output_file.write(
                json.dumps(tokenized_record, ensure_ascii=False) + "\n"
            )

            stories_written += 1

            if stories_written >= MAX_STORIES:
                break

    print("Tokenization completed.")
    print("Stories processed:", stories_written)
    print("Saved tokenized data to:", OUTPUT_FILE.resolve())


if __name__ == "__main__":
    main()