import json
import os
import argparse
from collections import Counter


def load_json_data(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def basic_clean(item):
    question = item.get('question', '').strip()
    chosen = item.get('response_chosen', '').strip()
    rejected = item.get('response_rejected', '').strip()

    if not question or not chosen or not rejected:
        return None, 'empty_field'

    if chosen == rejected:
        return None, 'identical'

    chosen_len = len(chosen)
    rejected_len = len(rejected)

    if chosen_len < 10:
        return None, 'chosen_too_short'

    if rejected_len < 5:
        return None, 'rejected_too_short'

    ratio = chosen_len / max(rejected_len, 1)
    if ratio > 20 or ratio < 0.05:
        return None, 'extreme_length_ratio'

    chosen_clean = chosen.replace('\n', ' ').strip()
    rejected_clean = rejected.replace('\n', ' ').strip()

    dpo_sample = {
        "chosen": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": chosen_clean}
        ],
        "rejected": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": rejected_clean}
        ]
    }
    return dpo_sample, 'ok'


def main():
    parser = argparse.ArgumentParser(description="Convert medical reward data to MiniMind DPO format")
    parser.add_argument("--input", type=str, default="dataset/medical/reward/train.json", help="输入文件路径")
    parser.add_argument("--output", type=str, default="dataset/medical_dpo.jsonl", help="输出 DPO 数据路径")
    parser.add_argument("--min_ratio", type=float, default=0.15, help="chosen/rejected 最小长度比（过滤极端长度差）")
    parser.add_argument("--max_ratio", type=float, default=10.0, help="chosen/rejected 最大长度比")
    parser.add_argument("--stats_only", action="store_true", help="只输出统计，不生成文件")
    args = parser.parse_args()

    raw_data = load_json_data(args.input)
    print(f"原始数据量: {len(raw_data)}")

    filter_reasons = Counter()
    converted = []

    for item in raw_data:
        sample, reason = basic_clean(item)
        if sample is None:
            filter_reasons[reason] += 1
        else:
            chosen_len = len(item['response_chosen'])
            rejected_len = len(item['response_rejected'])
            ratio = chosen_len / max(rejected_len, 1)
            if ratio < args.min_ratio or ratio > args.max_ratio:
                filter_reasons['length_ratio_filtered'] += 1
            else:
                converted.append(sample)

    print(f"\n清洗结果:")
    print(f"  保留: {len(converted)} 条")
    print(f"  过滤: {len(raw_data) - len(converted)} 条")
    print(f"\n过滤原因分布:")
    for reason, count in filter_reasons.most_common():
        print(f"  {reason}: {count}")

    if not args.stats_only:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            for sample in converted:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        print(f"\n已保存到: {args.output}")

    chosen_lens = [len(json.dumps(s['chosen'], ensure_ascii=False)) for s in converted]
    rejected_lens = [len(json.dumps(s['rejected'], ensure_ascii=False)) for s in converted]
    if chosen_lens:
        print(f"\n统计信息:")
        print(f"  chosen 平均长度: {sum(chosen_lens)/len(chosen_lens):.0f} 字符")
        print(f"  chosen 中位长度: {sorted(chosen_lens)[len(chosen_lens)//2]} 字符")
        print(f"  rejected 平均长度: {sum(rejected_lens)/len(rejected_lens):.0f} 字符")
        print(f"  rejected 中位长度: {sorted(rejected_lens)[len(rejected_lens)//2]} 字符")


if __name__ == "__main__":
    main()
