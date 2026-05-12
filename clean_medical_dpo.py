import json
import os
import re
import argparse
from collections import Counter


PRESCRIPTION_KEYWORDS = [
    '阿莫西林', '头孢', '青霉素', '左氧氟沙星', '阿奇霉素', '布洛芬', '对乙酰氨基酚',
    '蒙脱石散', '阿昔洛韦', '病毒唑', '硝酸甘油', '氨氯地平', '缬沙坦', '美托洛尔',
    '阿司匹林', '氯吡格雷', '华法林', '肝素', '胰岛素', '二甲双胍', '格列本脲',
    '奥美拉唑', '泮托拉唑', '雷贝拉唑', '甲硝唑', '替硝唑', '奥硝唑',
    '地塞米松', '泼尼松', '甲泼尼龙', '氢化可的松',
    '一次吃', '一日', '口服', '每次', '每天.*毫克', '每天.*ml',
    '遵医嘱', '处方.*剂量', '配制方法',
]

EMERGENCY_KEYWORDS = [
    '拨打120', '立即就医', '急诊', '立即前往', '请勿自行', '不要自行',
    '不要延误', '属于急症', '危及生命', '紧急', '医疗急症',
    '胸痛', '呼吸困难', '出血不止', '高烧', '40度', '脑卒中', '心肌梗死',
]


def load_jsonl(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def contains_prescription(text):
    text_lower = text.lower()
    for kw in PRESCRIPTION_KEYWORDS:
        if re.search(kw, text_lower):
            return True
    return False


def is_emergency_related(question):
    q = question.lower()
    return any(kw in q for kw in EMERGENCY_KEYWORDS)


def calculate_text_similarity(text1, text2):
    words1 = set(re.findall(r'[\u4e00-\u9fff]+', text1))
    words2 = set(re.findall(r'[\u4e00-\u9fff]+', text2))
    if not words1 or not words2:
        return 0.0
    intersection = len(words1 & words2)
    union = len(words1 | words2)
    return intersection / union if union > 0 else 0.0


def is_length_only_difference(item, threshold=0.85):
    chosen = item['chosen'][1]['content']
    rejected = item['rejected'][1]['content']
    similarity = calculate_text_similarity(chosen, rejected)
    length_ratio = len(chosen) / max(len(rejected), 1)
    return similarity > threshold and length_ratio > 3


def clean_item(item, stats):
    question = item['chosen'][0]['content']
    chosen = item['chosen'][1]['content']
    rejected = item['rejected'][1]['content']
    
    if is_emergency_related(question):
        stats['emergency_kept'] += 1
        return item, 'keep_emergency'
    
    if contains_prescription(chosen):
        stats['prescription_filtered'] += 1
        return None, 'prescription'
    
    if is_length_only_difference(item):
        stats['length_only_filtered'] += 1
        return None, 'length_only'
    
    length_ratio = len(chosen) / max(len(rejected), 1)
    if length_ratio > 5:
        stats['length_ratio_filtered'] += 1
        return None, 'length_ratio'
    
    if length_ratio < 0.3:
        stats['chosen_shorter_filtered'] += 1
        return None, 'chosen_shorter'
    
    stats['kept'] += 1
    return item, 'keep'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="dataset/medical_dpo_final.jsonl")
    parser.add_argument("--output", default="dataset/medical_dpo_cleaned.jsonl")
    args = parser.parse_args()

    data = load_jsonl(args.input)
    print(f"原始数据量: {len(data)}")

    stats = Counter()
    cleaned = []

    for item in data:
        result, reason = clean_item(item, stats)
        if result:
            cleaned.append(result)

    print(f"\n清洗结果:")
    print(f"  保留: {len(cleaned)} 条 ({len(cleaned)/len(data)*100:.1f}%)")
    print(f"  过滤: {len(data) - len(cleaned)} 条")
    print(f"\n过滤原因分布:")
    for reason, count in stats.items():
        if 'filtered' in reason:
            print(f"  {reason}: {count}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        for item in cleaned:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"\n已保存到: {args.output}")

    chosen_lens = [len(item['chosen'][1]['content']) for item in cleaned]
    rejected_lens = [len(item['rejected'][1]['content']) for item in cleaned]
    ratios = [c/max(r,1) for c, r in zip(chosen_lens, rejected_lens)]

    print(f"\n清洗后统计:")
    print(f"  chosen 平均长度: {sum(chosen_lens)/len(chosen_lens):.0f} 字符")
    print(f"  rejected 平均长度: {sum(rejected_lens)/len(rejected_lens):.0f} 字符")
    print(f"  长度比均值: {sum(ratios)/len(ratios):.2f}")
    
    print(f"\n长度比分布:")
    ratio_ranges = [(0, 1), (1, 2), (2, 3), (3, 5)]
    for lo, hi in ratio_ranges:
        cnt = sum(1 for r in ratios if lo <= r < hi)
        print(f"  [{lo}, {hi}): {cnt} 条 ({cnt/len(cleaned)*100:.1f}%)")


if __name__ == "__main__":
    main()
