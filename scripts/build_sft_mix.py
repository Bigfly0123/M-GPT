#!/usr/bin/env python3
"""
Mix a full primary SFT JSONL with a sampled secondary SFT JSONL.

Example:
    primary=medical SFT, secondary=general SFT, secondary_ratio=0.2
means:
    output = 100% primary + 20% of primary_count sampled from secondary.
"""
import argparse
import json
import random
from pathlib import Path


def count_lines(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def reservoir_sample_lines(path, k, rng):
    sample = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            if len(sample) < k:
                sample.append(line)
            else:
                j = rng.randrange(i)
                if j < k:
                    sample[j] = line
    return sample


def parse_json_line(line, path_for_error):
    try:
        return json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path_for_error}: {exc}") from exc


def write_mixed(primary_path, secondary_lines, output_path, rng):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    secondary_iter = iter(secondary_lines)
    primary_written = secondary_written = 0

    with open(primary_path, "r", encoding="utf-8") as primary, open(output_path, "w", encoding="utf-8") as out:
        for line in primary:
            line = line.strip()
            if not line:
                continue
            parse_json_line(line, primary_path)
            out.write(line + "\n")
            primary_written += 1

        for line in secondary_iter:
            parse_json_line(line, "secondary sample")
            out.write(line + "\n")
            secondary_written += 1

    # Shuffle after writing would require loading everything. Instead, callers can train with
    # train_full_sft.py, which shuffles indices each epoch before sampling batches.
    return primary_written, secondary_written


def parse_args():
    parser = argparse.ArgumentParser(description="Build mixed SFT dataset.")
    parser.add_argument("--primary", required=True, help="Primary SFT JSONL, kept completely.")
    parser.add_argument("--secondary", required=True, help="Secondary SFT JSONL, sampled.")
    parser.add_argument("--output", required=True, help="Output mixed JSONL.")
    parser.add_argument("--secondary_ratio", type=float, default=0.2, help="Sample this many secondary lines relative to primary count.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    primary_path = Path(args.primary)
    secondary_path = Path(args.secondary)
    output_path = Path(args.output)

    primary_count = count_lines(primary_path)
    secondary_count = count_lines(secondary_path)
    sample_count = min(round(primary_count * args.secondary_ratio), secondary_count)

    print(f"primary lines={primary_count}")
    print(f"secondary lines={secondary_count}")
    print(f"sampling secondary={sample_count}")

    secondary_lines = reservoir_sample_lines(secondary_path, sample_count, rng)
    rng.shuffle(secondary_lines)
    primary_written, secondary_written = write_mixed(primary_path, secondary_lines, output_path, rng)

    print(f"Wrote {primary_written + secondary_written} samples to {output_path}")
    print(f"primary={primary_written}, secondary={secondary_written}")


if __name__ == "__main__":
    main()
