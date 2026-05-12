#!/usr/bin/env python3
"""
Build a mixed JSONL file for medical continued pretraining.

Output format is compatible with PretrainDataset:
    {"text": "..."}
"""
import argparse
import json
import random
from pathlib import Path


TEXT_KEYS = (
    "text", "content", "input", "output", "question", "answer",
    "instruction", "response", "query", "title", "description"
)


def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc


def normalize_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [normalize_text(item) for item in value]
        return "\n".join(part for part in parts if part)
    if isinstance(value, dict):
        return extract_text(value)
    return str(value).strip()


def extract_conversations(conversations):
    parts = []
    for msg in conversations:
        if not isinstance(msg, dict):
            text = normalize_text(msg)
            if text:
                parts.append(text)
            continue
        role = normalize_text(msg.get("role") or msg.get("from"))
        content = normalize_text(msg.get("content") or msg.get("value") or msg.get("text"))
        if content:
            parts.append(f"{role}: {content}" if role else content)
    return "\n".join(parts).strip()


def extract_text(record):
    if not isinstance(record, dict):
        return normalize_text(record)

    if "conversations" in record:
        text = extract_conversations(record["conversations"])
        if text:
            return text

    if "messages" in record:
        text = extract_conversations(record["messages"])
        if text:
            return text

    parts = []
    for key in TEXT_KEYS:
        value = record.get(key)
        text = normalize_text(value)
        if text:
            parts.append(text)
    if parts:
        return "\n".join(parts).strip()

    # Last-resort generic flattening for unknown medical dataset schemas.
    for key, value in record.items():
        if key.startswith("_"):
            continue
        text = normalize_text(value)
        if text:
            parts.append(text)
    return "\n".join(parts).strip()


def load_jsonl_texts(path, min_chars):
    texts = []
    for record in iter_jsonl(path):
        text = extract_text(record)
        if len(text) >= min_chars:
            texts.append(text)
    return texts


def load_hf_texts(dataset_name, split, min_chars, subset=None, cache_dir=None):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Please install datasets to load HuggingFace datasets.") from exc

    kwargs = {}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    ds = load_dataset(dataset_name, subset, split=split, **kwargs) if subset else load_dataset(dataset_name, split=split, **kwargs)
    texts = []
    for record in ds:
        text = extract_text(record)
        if len(text) >= min_chars:
            texts.append(text)
    return texts


def sample_pool(pool, count, rng):
    if count <= 0 or not pool:
        return []
    if count <= len(pool):
        return rng.sample(pool, count)
    return [rng.choice(pool) for _ in range(count)]


def write_jsonl(path, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for text in texts:
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Build medical continued-pretrain mixed JSONL.")
    parser.add_argument("--medical_jsonl", type=str, nargs="*", default=None, help="Local medical JSONL/text-as-jsonl source(s).")
    parser.add_argument("--medical_hf_dataset", type=str, default=None, help="HuggingFace dataset name, e.g. shibing624/medical.")
    parser.add_argument("--medical_hf_subset", type=str, default=None, help="Optional HuggingFace subset/config name.")
    parser.add_argument("--medical_hf_split", type=str, default="train", help="HuggingFace split.")
    parser.add_argument("--general_jsonl", type=str, default="../dataset/pretrain_t2t_mini.jsonl", help="General Chinese pretrain JSONL.")
    parser.add_argument("--medical_sft_jsonl", type=str, default=None, help="Optional high-quality medical SFT JSONL.")
    parser.add_argument("--output", type=str, default="../dataset/pretrain_medical_mix.jsonl", help="Output JSONL path.")
    parser.add_argument("--total_samples", type=int, default=200000, help="Total output examples.")
    parser.add_argument("--medical_ratio", type=float, default=0.65, help="Medical pretrain ratio.")
    parser.add_argument("--general_ratio", type=float, default=0.25, help="General pretrain ratio.")
    parser.add_argument("--sft_ratio", type=float, default=0.10, help="Medical SFT text ratio.")
    parser.add_argument("--min_chars", type=int, default=20, help="Drop samples shorter than this.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_dir", type=str, default=None, help="Optional HuggingFace datasets cache dir.")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    ratio_sum = args.medical_ratio + args.general_ratio + args.sft_ratio
    if ratio_sum <= 0:
        raise ValueError("At least one ratio must be > 0.")

    medical_texts = []
    if args.medical_jsonl:
        for medical_path in args.medical_jsonl:
            medical_texts.extend(load_jsonl_texts(Path(medical_path), args.min_chars))
    if args.medical_hf_dataset:
        medical_texts.extend(load_hf_texts(
            args.medical_hf_dataset,
            args.medical_hf_split,
            args.min_chars,
            subset=args.medical_hf_subset,
            cache_dir=args.cache_dir,
        ))

    general_texts = load_jsonl_texts(Path(args.general_jsonl), args.min_chars) if args.general_ratio > 0 else []
    sft_texts = load_jsonl_texts(Path(args.medical_sft_jsonl), args.min_chars) if args.medical_sft_jsonl and args.sft_ratio > 0 else []

    if args.medical_ratio > 0 and not medical_texts:
        raise ValueError("No medical samples loaded. Provide --medical_jsonl or --medical_hf_dataset.")
    if args.general_ratio > 0 and not general_texts:
        raise ValueError("No general samples loaded. Check --general_jsonl.")
    if args.sft_ratio > 0 and args.medical_sft_jsonl and not sft_texts:
        raise ValueError("No SFT samples loaded. Check --medical_sft_jsonl.")

    medical_count = round(args.total_samples * args.medical_ratio / ratio_sum)
    general_count = round(args.total_samples * args.general_ratio / ratio_sum)
    sft_count = args.total_samples - medical_count - general_count
    if not sft_texts:
        medical_count += sft_count
        sft_count = 0

    mixed = []
    mixed.extend(sample_pool(medical_texts, medical_count, rng))
    mixed.extend(sample_pool(general_texts, general_count, rng))
    mixed.extend(sample_pool(sft_texts, sft_count, rng))
    rng.shuffle(mixed)

    write_jsonl(Path(args.output), mixed)
    print(f"Wrote {len(mixed)} samples to {args.output}")
    print(f"medical={medical_count}, general={general_count}, medical_sft={sft_count}")
    print(f"loaded pools: medical={len(medical_texts)}, general={len(general_texts)}, medical_sft={len(sft_texts)}")


if __name__ == "__main__":
    main()
