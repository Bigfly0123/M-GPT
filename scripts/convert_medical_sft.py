#!/usr/bin/env python3
"""
Convert shibing624/medical finetune JSONL to MiniMind SFT JSONL.

Input example:
    {"instruction": "...", "input": "", "output": "..."}

Output example:
    {"conversations": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
"""
import argparse
import json
from pathlib import Path


def read_jsonl(path):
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
    return "" if value is None else str(value).strip()


def build_user_text(record):
    instruction = normalize(record.get("instruction"))
    input_text = normalize(record.get("input"))
    if instruction and input_text:
        return f"{instruction}\n\n{input_text}"
    return instruction or input_text


def convert_file(input_path, output_path, min_prompt_chars=2, min_answer_chars=2, limit=None):
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = kept = skipped = 0
    with open(output_path, "w", encoding="utf-8") as out:
        for record in read_jsonl(input_path):
            total += 1
            user_text = build_user_text(record)
            assistant_text = normalize(record.get("output") or record.get("answer") or record.get("response"))
            if len(user_text) < min_prompt_chars or len(assistant_text) < min_answer_chars:
                skipped += 1
                continue

            sample = {
                "conversations": [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": assistant_text},
                ]
            }
            out.write(json.dumps(sample, ensure_ascii=False) + "\n")
            kept += 1
            if limit and kept >= limit:
                break

    print(f"Wrote {kept} samples to {output_path}")
    print(f"Read {total} records, skipped {skipped}")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert medical SFT JSONL to MiniMind SFT format.")
    parser.add_argument("--input", default="dataset/medical/finetune/train_zh_0.json", help="Input JSONL path.")
    parser.add_argument("--output", default="dataset/medical_sft_zh_minimind.jsonl", help="Output JSONL path.")
    parser.add_argument("--min_prompt_chars", type=int, default=2)
    parser.add_argument("--min_answer_chars", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="Optional max converted samples.")
    return parser.parse_args()


def main():
    args = parse_args()
    convert_file(
        args.input,
        args.output,
        min_prompt_chars=args.min_prompt_chars,
        min_answer_chars=args.min_answer_chars,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
