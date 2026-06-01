"""
preprocess.py - 文本预处理模块

负责中文文本清洗、分句、分词，构建知识片段。
"""

import re
import jieba


# 停用词表（精简版，避免过度过滤影响关键词匹配）
_STOP_WORDS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "也", "都",
    "这", "那", "该", "其", "它", "它们", "他", "她", "他们", "她们",
    "有", "没", "不", "被", "把", "让", "从", "到", "向", "对",
    "为", "以", "由", "于", "而", "但", "却", "如", "若", "因",
    # 下面这些词在特定问题中是关键词，仅在停用词表保留常见情况
    # 注意："哪些""什么""多少" 在问题中作为疑问词需要保留，这里不做停用
}

# 中文标点符号（用于清洗）
_CHINESE_PUNCTUATION = set("，。、；：？！""''【】（）《》—…·～")


def clean_text(text: str) -> str:
    """
    清洗文本：去除多余空白、空行，保留中文、英文、数字和常见标点。

    Args:
        text: 原始文本

    Returns:
        清洗后的文本
    """
    # 替换全角空格为普通空格
    text = text.replace("　", " ").replace("\xa0", " ")

    # 将连续空白字符（含换行）替换为单个空格
    text = re.sub(r"\s+", " ", text)

    # 去除重复标点（如 ........ 或 。。。。。。）
    text = re.sub(r"([。，、；：？！．])\1+", r"\1", text)

    # 只保留中文字符、英文字母、数字、常见标点
    allowed = re.compile(
        r"[^一-鿿"
        r"a-zA-Z0-9"
        r"、。，；：？！"
        r"“”‘’"
        r"—·"
        r"\(\)（）【】《》"
        r"\"\'"
        r"+\-/%]"
    )
    text = allowed.sub("", text)

    # 合并多余空格（保护句子内部基本格式）
    text = re.sub(r" +", " ", text).strip()

    return text


def split_sentences(text: str) -> list:
    """
    将文本切分为句子。

    策略：
    1. 以句号、问号、感叹号、换行符作为主切分标记
    2. 对非常长的句子（>120字）按分号、冒号、逗号辅助切分
    3. 保护短句（<20字左右）不单独成句，尝试与前句合并
    4. 滤除过短片段（<5字）

    Args:
        text: 清洗后的文本

    Returns:
        句子列表
    """
    # 第一步：以句号、问号、感叹号、换行符切分
    raw_sentences = re.split(r"(?<=[。！？\n])\s*", text)

    sentences = []
    for s in raw_sentences:
        s = s.strip()
        if not s:
            continue

        # 如果句子特别长（>120字），在分号或冒号处辅助切分
        if len(s) > 120:
            parts = re.split(r"(?<=[；：])\s*", s)
            for p in parts:
                p = p.strip()
                if p and len(p) >= 5:
                    # 对于分句后仍然很长的部分（>100字），在逗号处切分
                    if len(p) > 100:
                        sub_parts = re.split(r"(?<=[，])\s*", p)
                        for sp in sub_parts:
                            sp = sp.strip()
                            if sp and len(sp) >= 5:
                                sentences.append(sp)
                    else:
                        sentences.append(p)
        else:
            if len(s) >= 5:
                sentences.append(s)

    # 第二步：合并过短的连续句子（小于20字且不是句末）
    merged = []
    buffer = ""
    for s in sentences:
        if buffer:
            # 如果 buffer + 当前句不超过140字，合并
            candidate = buffer + s
            if len(candidate) <= 140:
                buffer = candidate
            else:
                merged.append(buffer)
                buffer = s
        elif len(s) < 20:
            # 短句暂存，尝试与下句合并
            buffer = s
        else:
            merged.append(s)
    if buffer:
        merged.append(buffer)

    # 最终过滤
    merged = [s for s in merged if len(s) >= 5]

    return merged


def tokenize(text: str) -> list:
    """
    使用jieba对中文文本进行分词。

    过滤停用词和空白字符，保留有意义的词汇。

    Args:
        text: 待分词的文本

    Returns:
        分词结果列表
    """
    words = jieba.lcut(text)
    filtered = []
    for w in words:
        w = w.strip()
        if not w:
            continue
        if w in _STOP_WORDS:
            continue
        # 过滤纯标点
        if re.match(r"^[^一-鿿a-zA-Z0-9]+$", w):
            continue
        filtered.append(w)
    return filtered


def build_passages(text: str) -> list:
    """
    构建知识片段列表。

    对正文进行清洗、分句、分词，每个片段包含 id、原文句子 text、分词结果 tokens。

    Args:
        text: 原始正文文本

    Returns:
        知识片段列表，每个元素为 dict，包含 id, text, tokens
    """
    cleaned = clean_text(text)
    sentences = split_sentences(cleaned)

    passages = []
    for i, sentence in enumerate(sentences):
        tokens = tokenize(sentence)
        passages.append({
            "id": i,
            "text": sentence,
            "tokens": tokens,
        })

    return passages


if __name__ == "__main__":
    # 测试
    sample = ("为响应国家人工智能发展战略，中山大学于2020年正式成立人工智能学院。"
              "学院定位于珠海校区办学，围绕人工智能学科，重点发展智能计算、智能感知、智能控制三大研究方向。")
    passages = build_passages(sample)
    for p in passages:
        print(f"[{p['id']}] {p['text']}")
        print(f"    分词: {p['tokens']}")
