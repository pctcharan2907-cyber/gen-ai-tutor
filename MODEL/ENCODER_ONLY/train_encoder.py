"""Train an encoder-only Transformer with a masked-language-model objective."""

import json
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

from MODEL.ENCODER_ONLY.encoder_model import EncoderOnlyTransformer
from MODEL.ENCODER_ONLY.mlm_dataset import MLMCollator, MLMDataset
from MODEL.ENCODER_ONLY.mlm_head import MLMHead

PROJECT_DIR = Path(__file__).resolve().parents[2]
TOKENIZER_FILE = PROJECT_DIR / "MODEL" / "TOKENIZATION" / "output" / "bpe_tokenizer.json"
TRAIN_FILE = PROJECT_DIR / "MODEL" / "TOKENIZATION" / "output" / "tokenized_data.jsonl"
VALIDATION_RAW_FILE = PROJECT_DIR / "MODEL" / "DATA" / "validation.jsonl"
VALIDATION_TOKENIZED_FILE = PROJECT_DIR / "MODEL" / "TOKENIZATION" / "output" / "validation_tokenized_data.jsonl"
CHECKPOINT_DIR = PROJECT_DIR / "MODEL" / "ENCODER_ONLY" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def env_int(name, default):
    value = os.getenv(name)
    return int(value) if value else default


# The supplied lesson configuration is kept as the default. Use environment
# variables for a smaller CPU smoke run or to tune training on your hardware.
MAX_SEQ_LEN = env_int("MLM_MAX_SEQ_LEN", 1179)
BATCH_SIZE = env_int("MLM_BATCH_SIZE", 2)
EPOCHS = env_int("MLM_EPOCHS", 1)
MAX_TRAIN_SAMPLES = env_int("MLM_MAX_TRAIN_SAMPLES", 0) or None
MAX_VALIDATION_SAMPLES = env_int("MLM_MAX_VALIDATION_SAMPLES", 0) or None
LEARNING_RATE = 0.0001
D_MODEL = 128
NUM_HEADS = 4
D_FF = 512
NUM_LAYERS = 2
DROPOUT_RATE = 0.1
MASK_PROBABILITY = 0.15

if MAX_SEQ_LEN < 3 or BATCH_SIZE < 1 or EPOCHS < 1:
    raise ValueError("Sequence length, batch size, and epochs must be positive (sequence length >= 3).")
for required_file in (TOKENIZER_FILE, TRAIN_FILE, VALIDATION_RAW_FILE):
    if not required_file.is_file():
        raise FileNotFoundError(f"Required training file not found: {required_file}")

random.seed(42)
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training device:", device)
print("Max sequence length:", MAX_SEQ_LEN)


def tokenize_validation_data(tokenizer):
    VALIDATION_TOKENIZED_FILE.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with VALIDATION_RAW_FILE.open("r", encoding="utf-8") as source, \
            VALIDATION_TOKENIZED_FILE.open("w", encoding="utf-8") as destination:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get("text", "") if isinstance(record, dict) else ""
            if not isinstance(text, str) or not text.strip():
                continue
            encoding = tokenizer.encode(text)
            destination.write(json.dumps({"tokens": encoding.tokens, "token_ids": encoding.ids}, ensure_ascii=False) + "\n")
            count += 1
    if count == 0:
        raise ValueError(f"No usable validation stories found in {VALIDATION_RAW_FILE}")
    print("Validation stories tokenized:", count)


tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
vocab_size = tokenizer.get_vocab_size()
pad_token_id = tokenizer.token_to_id("[PAD]")
if pad_token_id is None:
    raise ValueError("Tokenizer is missing the [PAD] token.")
print("Vocabulary size:", vocab_size)

tokenize_validation_data(tokenizer)
train_dataset = MLMDataset(
    data_file=TRAIN_FILE,
    tokenizer=tokenizer,
    max_seq_len=MAX_SEQ_LEN,
    mask_probability=MASK_PROBABILITY,
    max_samples=MAX_TRAIN_SAMPLES,
)
validation_dataset = MLMDataset(
    data_file=VALIDATION_TOKENIZED_FILE,
    tokenizer=tokenizer,
    max_seq_len=MAX_SEQ_LEN,
    mask_probability=MASK_PROBABILITY,
    max_samples=MAX_VALIDATION_SAMPLES,
)
print("Training stories:", len(train_dataset))
print("Validation stories:", len(validation_dataset))

collator = MLMCollator(pad_token_id=pad_token_id)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collator, num_workers=0)
validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collator, num_workers=0)

encoder = EncoderOnlyTransformer(
    vocab_size=vocab_size,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    d_ff=D_FF,
    num_layers=NUM_LAYERS,
    max_seq_len=MAX_SEQ_LEN,
    dropout_rate=DROPOUT_RATE,
).to(device)
mlm_head = MLMHead(d_model=D_MODEL, vocab_size=vocab_size).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
optimizer = torch.optim.AdamW(
    list(encoder.parameters()) + list(mlm_head.parameters()),
    lr=LEARNING_RATE,
)


def validate():
    encoder.eval()
    mlm_head.eval()
    random.seed(42)
    total_loss = 0.0
    total_masked_tokens = 0
    with torch.no_grad():
        for batch in validation_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            encoded, _ = encoder(input_ids, attention_mask)
            logits = mlm_head(encoded)
            total_loss += criterion(logits.reshape(-1, vocab_size), labels.reshape(-1)).item()
            total_masked_tokens += (labels != -100).sum().item()
    if total_masked_tokens == 0:
        raise ValueError("Validation set produced no masked tokens.")
    return total_loss / total_masked_tokens


best_validation_loss = float("inf")
for epoch in range(EPOCHS):
    encoder.train()
    mlm_head.train()
    total_loss = 0.0
    total_masked_tokens = 0
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for step, batch in enumerate(train_loader, start=1):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        masked_count = (labels != -100).sum().item()
        if masked_count == 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        encoded, _ = encoder(input_ids, attention_mask)
        logits = mlm_head(encoded)
        loss = criterion(logits.reshape(-1, vocab_size), labels.reshape(-1))
        normalized_loss = loss / masked_count
        normalized_loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_masked_tokens += masked_count
        if step == 1 or step % 100 == 0:
            print(f"Step {step}/{len(train_loader)} | loss {normalized_loss.item():.4f}")

    if total_masked_tokens == 0:
        raise ValueError("Training set produced no masked tokens.")
    train_loss = total_loss / total_masked_tokens
    validation_loss = validate()
    print(f"Training loss: {train_loss:.4f}")
    print(f"Validation loss: {validation_loss:.4f}")

    if validation_loss < best_validation_loss:
        best_validation_loss = validation_loss
        checkpoint_path = CHECKPOINT_DIR / "best_encoder_mlm.pt"
        temporary_path = checkpoint_path.with_suffix(".tmp")
        torch.save(
            {
                "epoch": epoch + 1,
                "encoder_state_dict": encoder.state_dict(),
                "mlm_head_state_dict": mlm_head.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": validation_loss,
                "config": {
                    "vocab_size": vocab_size,
                    "max_seq_len": MAX_SEQ_LEN,
                    "d_model": D_MODEL,
                    "num_heads": NUM_HEADS,
                    "d_ff": D_FF,
                    "num_layers": NUM_LAYERS,
                    "dropout_rate": DROPOUT_RATE,
                },
            },
            temporary_path,
        )
        temporary_path.replace(checkpoint_path)
        print("Best checkpoint saved:", checkpoint_path)

print("\nEncoder MLM training completed.")
print(f"Best validation loss: {best_validation_loss:.4f}")
