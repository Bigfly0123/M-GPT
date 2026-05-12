#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
医学 SFT 数据清洗 + Medical-O1 整合工具

功能：
1. 自动过滤低质量数据（硬规则）
2. 质量评分，筛选高质量数据（软规则）
3. 整合 Medical-O1 数据集
4. 生成最终训练数据
"""

import json
import random
import re
from pathlib import Path
from typing import List, Dict, Tuple

# ==================== 配置区域 ====================

# 输入文件路径
EXISTING_DATA_PATH = 'dataset/sft_medical_full_plus_general_20.jsonl'
MEDICAL_O1_PATH = 'dataset/medical_o1_temp/medical_o1_sft.json'

# 输出文件路径
CLEANED_DATA_PATH = 'dataset/sft_medical_cleaned.jsonl'
MERGED_DATA_PATH = 'dataset/sft_medical_o1_merged_final.jsonl'

# 清洗参数配置
MIN_ANSWER_LENGTH = 30  # 最小回答长度
MAX_KEYWORD_DENSITY = 3  # 最大关键词密度（分号/顿号数量）
MIN_QUALITY_SCORE = 2  # 最低质量评分（0-4 分）

# 整合参数
TARGET_EXISTING_DATA = 100000  # 目标保留的现有数据量（从 155 万中筛选 10 万高质量，适配 160M 模型）
USE_ALL_MEDICAL_O1 = True  # 是否使用全部 Medical-O1 数据

# ==================== 数据加载函数 ====================

def load_existing_data(filepath: str) -> List[Dict]:
    """加载现有 SFT 数据"""
    print(f"\n【1/6】正在加载现有数据：{filepath}")
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            try:
                data.append(json.loads(line))
                if (i + 1) % 100000 == 0:
                    print(f"  已加载 {i+1:,} 条...")
            except:
                pass
    print(f"✓ 加载完成，共 {len(data):,} 条")
    return data

def load_medical_o1_data(filepath: str) -> List[Dict]:
    """加载 Medical-O1 数据"""
    print(f"\n【2/6】正在加载 Medical-O1 数据：{filepath}")
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"✓ 加载完成，共 {len(data):,} 条")
    return data

# ==================== 数据清洗函数 ====================

def hard_filter(item: Dict) -> Tuple[bool, str]:
    """
    硬规则过滤
    返回：(是否保留，过滤原因)
    """
    if 'conversations' not in item:
        return False, "无 conversations 字段"
    
    conversations = item['conversations']
    if len(conversations) < 2:
        return False, "对话轮数不足"
    
    question = conversations[0].get('content', '')
    answer = conversations[1].get('content', '')
    
    # 规则 1：回答过短
    if len(answer) < MIN_ANSWER_LENGTH:
        return False, f"回答过短 ({len(answer)}字符)"
    
    # 规则 2：关键词堆砌
    semicolon_count = answer.count(';') + answer.count(';') + answer.count('、')
    if semicolon_count >= MAX_KEYWORD_DENSITY and len(answer) < 100:
        return False, f"关键词堆砌 ({semicolon_count}个)"
    
    # 规则 3：重复提问内容
    if len(question) > 20 and question[:20] in answer:
        return False, "重复提问内容"
    
    # 规则 4：套话敷衍
    meaningless_patterns = [
        '欢迎回访', '具体情况', '建议到医院', '建议及时就医', 
        '对症治疗', '遵医嘱', '定期复查', '保持良好的心态'
    ]
    if any(p in answer for p in meaningless_patterns) and len(answer) < 150:
        return False, "套话敷衍"
    
    # 规则 5：非医学内容
    non_medical_keywords = ['安全文化', '风险评估', '人员配置', '工作量']
    if any(kw in question for kw in non_medical_keywords):
        return False, "非医学内容"
    
    # 规则 6：纯英文数据（如果你的目标是中文为主）
    # 如果 Medical-O1 是英文，这里可以保留英文，让模型学习中英文
    # chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', answer))
    # english_chars = len(re.findall(r'[a-zA-Z]', answer))
    # if english_chars > chinese_chars * 2:
    #     return False, "纯英文数据"
    
    return True, "通过"

def calculate_quality_score(item: Dict) -> int:
    """
    质量评分（0-4 分）
    评分标准：
    1. 回答长度适中（100-500 字符）：+1 分
    2. 包含医学术语但不堆砌：+1 分
    3. 有完整句子结构：+1 分
    4. 无错别字/语病（简单检测）：+1 分
    """
    if 'conversations' not in item:
        return 0
    
    answer = item['conversations'][1].get('content', '')
    score = 0
    
    # 评分 1：长度适中
    if 100 <= len(answer) <= 500:
        score += 1
    
    # 评分 2：医学术语（检测常见医学词汇）
    medical_terms = ['患者', '症状', '诊断', '治疗', '药物', '检查', '疾病', '临床', '医生', '医院']
    term_count = sum(1 for term in medical_terms if term in answer)
    if 2 <= term_count <= 8:  # 有术语但不堆砌
        score += 1
    
    # 评分 3：完整句子结构（检测标点符号）
    if answer.count('。') >= 2 or (answer.count('，') >= 3 and answer.count('。') >= 1):
        score += 1
    
    # 评分 4：无明显语病（简单检测，检测重复字符）
    if not re.search(r'(.{2,})\1{2,}', answer):  # 没有连续重复 3 次以上的片段
        score += 1
    
    return score

def clean_data(data: List[Dict]) -> List[Dict]:
    """
    数据清洗主流程
    """
    print(f"\n【3/6】正在清洗数据...")
    print(f"  原始数据：{len(data):,} 条")
    
    # Step 1: 硬规则过滤
    print("\n  Step 1: 硬规则过滤...")
    filtered_data = []
    filter_stats = {}
    
    for i, item in enumerate(data):
        passed, reason = hard_filter(item)
        if passed:
            filtered_data.append(item)
        else:
            filter_stats[reason] = filter_stats.get(reason, 0) + 1
        
        if (i + 1) % 100000 == 0:
            print(f"    已处理 {i+1:,} 条，当前保留 {len(filtered_data):,} 条...")
    
    print(f"  硬规则过滤后：{len(filtered_data):,} 条")
    print(f"  过滤统计：")
    for reason, count in sorted(filter_stats.items(), key=lambda x: -x[1])[:10]:
        print(f"    {reason}: {count:,}条")
    
    # Step 2: 质量评分
    print("\n  Step 2: 质量评分...")
    scored_data = []
    for i, item in enumerate(filtered_data):
        score = calculate_quality_score(item)
        scored_data.append((score, item))
        
        if (i + 1) % 100000 == 0:
            print(f"    已评分 {i+1:,} 条...")
    
    # 按评分排序
    scored_data.sort(key=lambda x: -x[0])
    
    # 统计评分分布
    score_dist = {}
    for score, _ in scored_data:
        score_dist[score] = score_dist.get(score, 0) + 1
    
    print(f"  评分分布：")
    for score in sorted(score_dist.keys(), reverse=True):
        count = score_dist[score]
        pct = count / len(scored_data) * 100
        print(f"    {score}分：{count:,}条 ({pct:.1f}%)")
    
    # Step 3: 筛选高质量数据
    print(f"\n  Step 3: 筛选高质量数据（≥{MIN_QUALITY_SCORE}分）...")
    high_quality_data = [item for score, item in scored_data if score >= MIN_QUALITY_SCORE]
    print(f"  高质量数据：{len(high_quality_data):,}条")
    
    # Step 4: 如果数据量太大，随机抽样
    if len(high_quality_data) > TARGET_EXISTING_DATA:
        print(f"  数据量过大，随机抽样至 {TARGET_EXISTING_DATA:,}条...")
        high_quality_data = random.sample(high_quality_data, TARGET_EXISTING_DATA)
    
    print(f"\n✓ 清洗完成，最终保留：{len(high_quality_data):,}条")
    
    return high_quality_data

# ==================== Medical-O1 转换函数 ====================

def convert_medical_o1_to_minimind(o1_data: List[Dict], include_cot: bool = False) -> List[Dict]:
    """
    将 Medical-O1 转换为 MiniMind 格式
    
    Args:
        o1_data: Medical-O1 原始数据
        include_cot: 是否在回答中包含推理过程（Complex_CoT）
    """
    print(f"\n【4/6】正在转换 Medical-O1 数据格式...")
    print(f"  模式：{'包含推理过程' if include_cot else '仅最终答案'}")
    
    converted = []
    for i, item in enumerate(o1_data):
        question = item.get('Question', '')
        cot = item.get('Complex_CoT', '')
        response = item.get('Response', '')
        
        # 跳过空数据
        if not question or not response:
            continue
        
        # 构建回答
        if include_cot:
            full_response = f"【Reasoning】\n{cot}\n\n【Answer】\n{response}"
        else:
            full_response = response
        
        minimind_format = {
            "conversations": [
                {
                    "role": "user",
                    "content": question
                },
                {
                    "role": "assistant",
                    "content": full_response
                }
            ]
        }
        
        converted.append(minimind_format)
        
        if (i + 1) % 5000 == 0:
            print(f"  已转换 {i+1:,} 条...")
    
    print(f"✓ 转换完成，共 {len(converted):,}条")
    return converted

# ==================== 数据整合函数 ====================

def merge_datasets(o1_data: List[Dict], existing_data: List[Dict], output_path: str):
    """
    整合两个数据集
    """
    print(f"\n【5/6】正在整合数据集...")
    print(f"  Medical-O1 数据：{len(o1_data):,} 条")
    print(f"  清洗后现有数据：{len(existing_data):,} 条")
    
    # 计算混合比例
    total = len(o1_data) + len(existing_data)
    o1_ratio = len(o1_data) / total * 100
    existing_ratio = len(existing_data) / total * 100
    
    print(f"\n  混合比例：")
    print(f"    Medical-O1: {len(o1_data):,}条 ({o1_ratio:.1f}%)")
    print(f"    现有数据：{len(existing_data):,}条 ({existing_ratio:.1f}%)")
    print(f"    总计：{total:,}条")
    
    # 合并并打乱
    merged = o1_data + existing_data
    random.shuffle(merged)
    
    # 保存
    print(f"\n  正在保存到：{output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in merged:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    file_size = Path(output_path).stat().st_size / 1024 / 1024
    print(f"✓ 保存完成！文件大小：{file_size:.1f} MB")
    
    return merged

# ==================== 主流程 ====================

def main():
    print("=" * 80)
    print("医学 SFT 数据清洗 + Medical-O1 整合工具")
    print("=" * 80)
    
    # 加载数据
    existing_data = load_existing_data(EXISTING_DATA_PATH)
    medical_o1_data = load_medical_o1_data(MEDICAL_O1_PATH)
    
    # 清洗现有数据
    cleaned_existing = clean_data(existing_data)
    
    # 转换 Medical-O1（包含推理过程）
    print("\n💡 重要：包含推理过程（Complex_CoT）")
    print("   这将教会模型如何像医生一样思考，而不仅仅是给出答案")
    print("   医学模型的核心价值：临床推理能力！")
    o1_converted = convert_medical_o1_to_minimind(medical_o1_data, include_cot=True)
    
    # 整合数据
    merged = merge_datasets(o1_converted, cleaned_existing, MERGED_DATA_PATH)
    
    # 保存清洗后的现有数据（单独一份）
    print(f"\n【6/6】正在保存清洗后的数据...")
    with open(CLEANED_DATA_PATH, 'w', encoding='utf-8') as f:
        for item in cleaned_existing:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"✓ 保存到：{CLEANED_DATA_PATH}")
    
    # 最终统计
    print("\n" + "=" * 80)
    print("【最终统计】")
    print("=" * 80)
    print(f"原始现有数据：{len(existing_data):,} 条")
    print(f"清洗后现有数据：{len(cleaned_existing):,} 条 ({len(cleaned_existing)/len(existing_data)*100:.1f}%)")
    print(f"Medical-O1 数据：{len(o1_converted):,} 条")
    print(f"整合后数据：{len(merged):,} 条")
    print(f"Medical-O1 占比：{len(o1_converted)/len(merged)*100:.1f}%")
    print(f"现有数据占比：{len(cleaned_existing)/len(merged)*100:.1f}%")
    
    print("\n" + "=" * 80)
    print("【数据特点】")
    print("=" * 80)
    print("Medical-O1:")
    print("  ✓ 英文医学推理题（USMLE 风格）")
    print("  ✓ 高质量，经过验证")
    print("  ✓ 培养临床推理能力")
    print("\n清洗后现有数据:")
    print("  ✓ 中文医学问答为主")
    print("  ✓ 覆盖多科室")
    print("  ✓ 过滤掉低质量样本")
    print("  ✓ 质量评分≥2 分")
    
    print("\n" + "=" * 80)
    print("✅ 数据整合完成！")
    print("=" * 80)
    print("\n【下一步操作】")
    print("1. 检查数据质量：")
    print(f"   head -5 {MERGED_DATA_PATH} | python -c \"import json,sys; [print(json.dumps(json.loads(line), indent=2, ensure_ascii=False)[:300]) for line in sys.stdin]\"")
    print("\n2. 使用新数据重新训练 SFT：")
    print("   python train_sft.py \\")
    print("       --data_path ../dataset/sft_medical_o1_merged_final.jsonl \\")
    print("       --hidden_size 1024 \\")
    print("       --num_hidden_layers 12 \\")
    print("       --epochs 2 \\")
    print("       --batch_size 4 \\")
    print("       --accumulation_steps 4 \\")
    print("       --learning_rate 3e-4 \\")
    print("       --max_seq_len 512 \\")
    print("       --save_weight full_sft_medical_o1_1024_v2 \\")
    print("       --dtype bfloat16 \\")
    print("       --from_weight pretrain_1024_medical_cpt_v2 \\")
    print("       --save_dir ../out")
    print("\n3. 训练完成后测试模型效果")

if __name__ == '__main__':
    main()
