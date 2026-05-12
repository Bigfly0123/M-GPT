#!/usr/bin/env python3
"""
Build a medical CPT dataset with separate source ratios.

Output format:
    {"text": "..."}
"""
import argparse
import json
import random
from pathlib import Path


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


def normalize(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(filter(None, (normalize(item) for item in value)))
    if isinstance(value, dict):
        return extract_text(value)
    return str(value).strip()


def extract_conversations(conversations):
    parts = []
    for msg in conversations:
        if not isinstance(msg, dict):
            text = normalize(msg)
            if text:
                parts.append(text)
            continue
        role = normalize(msg.get("role") or msg.get("from"))
        content = normalize(msg.get("content") or msg.get("value") or msg.get("text"))
        if content:
            parts.append(f"{role}: {content}" if role else content)
    return "\n".join(parts).strip()


def extract_text(record):
    if not isinstance(record, dict):
        return normalize(record)
    if "conversations" in record:
        text = extract_conversations(record["conversations"])
        if text:
            return text
    if "messages" in record:
        text = extract_conversations(record["messages"])
        if text:
            return text
    if "text" in record:
        return normalize(record["text"])

    parts = []
    for key in ("instruction", "input", "output", "question", "answer", "response", "content"):
        text = normalize(record.get(key))
        if text:
            parts.append(text)
    return "\n".join(parts).strip()


def load_texts(path, min_chars):
    texts = []
    for record in iter_jsonl(path):
        text = extract_text(record)
        if len(text) >= min_chars:
            texts.append(text)
    return texts


def sample(pool, count, rng):
    if count <= 0:
        return []
    if not pool:
        raise ValueError("Cannot sample from an empty pool.")
    if count <= len(pool):
        return rng.sample(pool, count)
    return [rng.choice(pool) for _ in range(count)]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for text in rows:
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Build separated-ratio medical CPT JSONL.")
    parser.add_argument("--encyclopedia", default="dataset/medical/pretrain/train_encyclopedia.json")
    parser.add_argument("--book", default="dataset/medical/pretrain/medical_book_zh.json")
    parser.add_argument("--general", default="dataset/pretrain_t2t_mini.jsonl")
    parser.add_argument("--medical_sft", default="dataset/medical/finetune/train_zh_0.json")
    parser.add_argument("--output", default="dataset/pretrain_medical_cpt_v2_60_15_20_5.jsonl")
    parser.add_argument("--total_samples", type=int, default=600000)
    parser.add_argument("--encyclopedia_ratio", type=float, default=0.60)
    parser.add_argument("--book_ratio", type=float, default=0.15)
    parser.add_argument("--general_ratio", type=float, default=0.20)
    parser.add_argument("--sft_ratio", type=float, default=0.05)
    parser.add_argument("--min_chars", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    ratio_sum = args.encyclopedia_ratio + args.book_ratio + args.general_ratio + args.sft_ratio
    if ratio_sum <= 0:
        raise ValueError("Ratio sum must be positive.")

    counts = {
        "encyclopedia": round(args.total_samples * args.encyclopedia_ratio / ratio_sum),
        "book": round(args.total_samples * args.book_ratio / ratio_sum),
        "general": round(args.total_samples * args.general_ratio / ratio_sum),
    }
    counts["medical_sft"] = args.total_samples - counts["encyclopedia"] - counts["book"] - counts["general"]

    pools = {
        "encyclopedia": load_texts(Path(args.encyclopedia), args.min_chars),
        "book": load_texts(Path(args.book), args.min_chars),
        "general": load_texts(Path(args.general), args.min_chars),
        "medical_sft": load_texts(Path(args.medical_sft), args.min_chars),
    }

    rows = []
    for name in ("encyclopedia", "book", "general", "medical_sft"):
        rows.extend(sample(pools[name], counts[name], rng))
    rng.shuffle(rows)
    write_jsonl(Path(args.output), rows)

    print(f"Wrote {len(rows)} samples to {args.output}")
    for name in ("encyclopedia", "book", "general", "medical_sft"):
        repeat = counts[name] / len(pools[name]) if pools[name] else 0
        print(f"{name}: selected={counts[name]}, pool={len(pools[name])}, avg_repeat={repeat:.2f}")


if __name__ == "__main__":
    main()
