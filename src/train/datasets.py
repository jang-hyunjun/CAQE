# train/datasets.py

import json
import random

import torch
from torch.utils.data import Dataset, DataLoader


class SentenceDataset(Dataset):
    def __init__(self, sentences):
        self.sentences = sentences

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        return self.sentences[idx]


def read_jsonl_texts(path, text_key="text"):
    """
    jsonl 파일에서 text만 읽음.

    각 줄 예시:
    {"text": "hello world"}
    """
    texts = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            obj = json.loads(line)

            text = str(obj.get(text_key, "")).strip()

            if text:
                texts.append(text)

    return texts


def prepare_sentences(
    texts,
    min_words_gt=2,
    target_samples=None,
    seed=42,
):
    sentences = [
        str(t).strip()
        for t in texts
        if len(str(t).split()) > min_words_gt
    ]

    if target_samples is not None and len(sentences) > target_samples:
        rng = random.Random(seed)
        sentences = rng.sample(sentences, target_samples)

    return sentences


def train_val_split(
    sentences,
    val_ratio=0.1,
    seed=42,
):
    rng = random.Random(seed)

    sentences = list(sentences)
    rng.shuffle(sentences)

    n_val = int(len(sentences) * val_ratio)

    val_sentences = sentences[:n_val]
    train_sentences = sentences[n_val:]

    return train_sentences, val_sentences


def get_special_token_ids(tokenizer):
    special_ids = set()

    for attr in [
        "cls_token_id",
        "sep_token_id",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
    ]:
        token_id = getattr(tokenizer, attr, None)

        if token_id is not None:
            special_ids.add(token_id)

    return special_ids


class HiddenTokenCollator:
    def __init__(
        self,
        tokenizer,
        base_model,
        device,
        max_length=128,
        vocab_size=None,
        special_ids=None,
    ):
        self.tokenizer = tokenizer
        self.base_model = base_model
        self.device = device
        self.max_length = max_length
        self.vocab_size = vocab_size

        if special_ids is None:
            special_ids = get_special_token_ids(tokenizer)

        self.special_ids = set(special_ids)

    def __call__(self, batch_texts):
        inputs = self.tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"].bool()

        self.base_model.eval()

        with torch.no_grad():
            hidden = self.base_model(**inputs).last_hidden_state

        valid = attention_mask.clone()

        for token_id in self.special_ids:
            valid &= input_ids != token_id

        hidden_vectors = hidden[valid]
        target_ids = input_ids[valid]

        if self.vocab_size is not None:
            vocab_mask = target_ids < self.vocab_size
            hidden_vectors = hidden_vectors[vocab_mask]
            target_ids = target_ids[vocab_mask]

        return {
            "hidden_vectors": hidden_vectors,
            "target_ids": target_ids,
        }


def build_dataloaders(
    train_sentences,
    val_sentences,
    tokenizer,
    base_model,
    device,
    batch_size=64,
    max_length=128,
    vocab_size=None,
    num_workers=0,
):
    collator = HiddenTokenCollator(
        tokenizer=tokenizer,
        base_model=base_model,
        device=device,
        max_length=max_length,
        vocab_size=vocab_size,
    )

    train_loader = DataLoader(
        SentenceDataset(train_sentences),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        SentenceDataset(val_sentences),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
    )

    return train_loader, val_loader