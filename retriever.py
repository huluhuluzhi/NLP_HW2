"""
retriever.py - 混合检索模块

实现 HybridRetriever 类，使用 TF-IDF 相似度、关键词覆盖率、
领域关键词加权三种方法混合排序，检索与问题最相关的候选证据句。
"""

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from preprocess import tokenize


def _jieba_tokenizer(text: str) -> list:
    """用于 TfidfVectorizer 的分词器包装。"""
    return tokenize(text)


# 领域关键词加权表：
# 当问题的关键词匹配这些领域词时，为对应的候选句加分。
_DOMAIN_BONUS_RULES = [
    # (问题触发词列表, 证据句加分关键词列表)
    (["成立", "建立", "创建", "组建"],
     ["成立", "正式成立", "建立"]),
    (["研究方向"],
     ["智能计算", "智能感知", "智能控制", "研究方向", "重点发展", "科技攻关"]),
    (["教职工", "教师", "师资"],
     ["教职工", "专任教师", "教授", "副教授", "师资队伍", "管理服务团队"]),
    (["育人理念", "办学理念", "教育理念"],
     ["厚基强智", "创新赋能", "育人理念", "厚基", "强智", "创新", "赋能"]),
    (["平台", "实验室", "实验平台", "科研平台"],
     ["国家级科研平台", "省部级实验室", "重点实验室", "实验平台", "实验室",
      "群体智能", "高性能计算", "公共平台", "前沿实验中心", "大数据分析",
      "先进计算网络", "智能感知", "计算机视觉", "跨域集群", "科研平台",
      "机器人中心", "训练场", "实验装备"]),
    (["学生", "在校学生", "本科生", "研究生"],
     ["在校学生", "本科生", "硕士研究生", "博士研究生", "在校"]),
    (["专业", "本科", "研究生专业"],
     ["人工智能专业", "计算机科学与技术", "控制科学与工程", "本科阶段", "研究生阶段"]),
    (["研究生", "硕士", "博士"],
     ["研究生阶段", "硕士研究生", "博士研究生", "研究生"]),
    (["毕业生", "深造", "就业", "毕业"],
     ["本科毕业生", "深造", "就业率", "就业质量", "企事业单位"]),
]


def _compute_keyword_coverage(question_tokens: list, passage_tokens: list) -> float:
    """
    计算问题关键词在候选句中的覆盖率。

    关键词定义为：问题分词结果中去掉停用词后的词汇。
    覆盖率 = 在候选句中出现的关键词数 / 问题关键词总数。

    Args:
        question_tokens: 问题分词结果
        passage_tokens: 候选句分词结果

    Returns:
        覆盖率分数（0 ~ 1）
    """
    if not question_tokens:
        return 0.0

    passage_set = set(passage_tokens)
    matched = sum(1 for token in question_tokens if token in passage_set)
    return matched / len(question_tokens)


def _compute_domain_bonus(question: str, passage_text: str) -> float:
    """
    计算领域关键词加权分数。

    遍历所有领域规则，如果问题中出现了某条规则的触发词，
    则检查候选句中是否包含对应的加分关键词。

    Args:
        question: 用户问题原文
        passage_text: 候选句原文

    Returns:
        领域加权分数（每条匹配规则贡献 0~1，取平均值）
    """
    bonuses = []
    for trigger_words, bonus_keywords in _DOMAIN_BONUS_RULES:
        # 检查问题中是否包含触发词
        if any(tw in question for tw in trigger_words):
            # 检查候选句中包含多少个加分关键词
            matched = sum(1 for kw in bonus_keywords if kw in passage_text)
            if matched > 0:
                # 归一化：越大越接近1
                score = min(1.0, matched / len(bonus_keywords) * 2)
                bonuses.append(score)

    if not bonuses:
        return 0.0
    return sum(bonuses) / len(bonuses)


class HybridRetriever:
    """
    混合检索器。

    结合 TF-IDF 余弦相似度、关键词覆盖率、领域关键词加权，
    从知识片段中检索与问题最相关的候选证据句。

    参数:
        passages: 知识片段列表，每个元素为 dict，包含 id, text, tokens
    """

    def __init__(self, passages: list):
        self.passages = passages
        self._texts = [p["text"] for p in passages]
        self._build_tfidf()

    def _build_tfidf(self):
        """构建 TF-IDF 向量化器并拟合文档。"""
        self._vectorizer = TfidfVectorizer(tokenizer=_jieba_tokenizer)
        self._tfidf_matrix = self._vectorizer.fit_transform(self._texts)

    def _compute_tfidf_scores(self, question: str) -> np.ndarray:
        """
        计算问题与每个知识片段的 TF-IDF 余弦相似度。

        Args:
            question: 用户问题

        Returns:
            每个片段的相似度分数数组
        """
        q_vec = self._vectorizer.transform([question])
        # 余弦相似度 = 归一化后内积
        scores = (q_vec @ self._tfidf_matrix.T).toarray().flatten()
        return scores

    def retrieve(self, question: str, top_k: int = 3) -> list:
        """
        检索与问题最相关的 top_k 个候选证据句。

        混合评分公式：
            final_score = 0.6 * tfidf_score + 0.3 * keyword_score + 0.1 * domain_bonus

        Args:
            question: 用户问题
            top_k: 返回的候选证据句数量

        Returns:
            候选证据句列表，每个元素为 dict:
                - text: 句子原文
                - score: 混合评分
                - passage_id: 片段编号
        """
        # 对问题进行分词
        q_tokens = tokenize(question)

        # 计算各项分数
        tfidf_scores = self._compute_tfidf_scores(question)
        keyword_scores = np.array([
            _compute_keyword_coverage(q_tokens, p["tokens"])
            for p in self.passages
        ])
        domain_bonuses = np.array([
            _compute_domain_bonus(question, p["text"])
            for p in self.passages
        ])

        # 归一化 TF-IDF 分数到 [0, 1]
        if tfidf_scores.max() > 0:
            tfidf_scores = tfidf_scores / tfidf_scores.max()

        # 混合评分
        final_scores = (
            0.6 * tfidf_scores
            + 0.3 * keyword_scores
            + 0.1 * domain_bonuses
        )

        # 排序取 top_k
        top_indices = np.argsort(final_scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "text": self.passages[idx]["text"],
                "score": round(float(final_scores[idx]), 4),
                "passage_id": self.passages[idx]["id"],
            })

        return results


if __name__ == "__main__":
    # 测试
    from preprocess import build_passages
    sample = ("为响应国家人工智能发展战略，中山大学于2020年正式成立人工智能学院。"
              "学院现有教职工44人，其中专任教师26人。"
              "学院秉持“厚基强智，创新赋能”的育人理念。")
    passages = build_passages(sample)
    retriever = HybridRetriever(passages)
    results = retriever.retrieve("学院有多少教职工？", top_k=2)
    for r in results:
        print(f"[score={r['score']:.4f}] {r['text'][:80]}")
