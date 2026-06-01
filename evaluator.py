"""
evaluator.py - 评测模块

使用预定义的测试问题集，评测问答系统的表现，
并将结果保存为 JSON 文件。
"""

import os
import sys
import json
import time

# 设置标准输出编码为 UTF-8，解决 Windows 终端 GBK 编码问题
if sys.stdout.encoding and sys.stdout.encoding.upper() not in ("UTF-8", "UTF8"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

from crawler import load_or_fetch_document
from preprocess import build_passages
from retriever import HybridRetriever
from main import answer_question


# ========== 测试问题集 ==========

TEST_QUESTIONS = [
    # ---- 作业指定的 5 个必测问题 ----
    {
        "id": 1,
        "question": "中山大学人工智能学院是哪一年成立的？",
        "expected": "2020年",
        "expected_intent": "document_qa",
    },
    {
        "id": 2,
        "question": "中山大学人工智能学院三大研究方向是什么？",
        "expected": "智能计算、智能感知、智能控制",
        "expected_intent": "document_qa",
    },
    {
        "id": 3,
        "question": "中山大学人工智能学院现有教职工有多少？",
        "expected": "44人",
        "expected_intent": "document_qa",
    },
    {
        "id": 4,
        "question": "中山大学人工智能学院育人理念是什么？",
        "expected": "厚基强智，创新赋能",
        "expected_intent": "document_qa",
    },
    {
        "id": 5,
        "question": "中山大学人工智能学院牵头建设的实验平台和科研实验室有哪些？",
        "expected": (
            "2个国家级科研平台、3个省部级实验室、1个珠海市重点实验室，"
            "群体智能研究中心、高性能计算公共平台（珠海校区），"
            "大数据分析、先进计算网络、智能感知、计算机视觉、"
            "跨域集群智能协同技术等教学科研实验室"
        ),
        "expected_intent": "document_qa",
    },
    # ---- 非文档交互与越界问题 ----
    {
        "id": 6,
        "question": "你好",
        "expected": "问候模板回复",
        "expected_intent": "greeting",
    },
    {
        "id": 7,
        "question": "你是谁？",
        "expected": "系统身份模板回复",
        "expected_intent": "identity",
    },
    {
        "id": 8,
        "question": "你可以回答哪些问题？",
        "expected": "能力范围模板回复",
        "expected_intent": "capability",
    },
    {
        "id": 9,
        "question": "今天天气怎么样？",
        "expected": "越界提示",
        "expected_intent": "out_of_scope",
    },
    {
        "id": 10,
        "question": "中山大学人工智能学院的食堂好吃吗？",
        "expected": "越界或低置信度拒答",
        "expected_intent": ["out_of_scope", "low_confidence"],
    },
    # ---- 额外文档问题 ----
    {
        "id": 11,
        "question": "学院本科阶段设置了什么专业？",
        "expected": "人工智能专业",
        "expected_intent": "document_qa",
    },
    {
        "id": 12,
        "question": "学院目前有多少在校学生？",
        "expected": "876人",
        "expected_intent": "document_qa",
    },
    {
        "id": 13,
        "question": "学院目前有多少本科生？",
        "expected": "675人",
        "expected_intent": "document_qa",
    },
    {
        "id": 14,
        "question": "学院目前有多少硕士研究生？",
        "expected": "146人",
        "expected_intent": "document_qa",
    },
    {
        "id": 15,
        "question": "学院有多少名专任教师？",
        "expected": "26人",
        "expected_intent": "document_qa",
    },
    {
        "id": 16,
        "question": "学院有多少名教授？",
        "expected": "8人",
        "expected_intent": "document_qa",
    },
]


def judge_correct(system_answer: str, expected: str) -> bool:
    """
    判断系统答案是否正确。

    采用宽松匹配策略：
    - 预期答案中的关键词是否出现在系统答案中
    - 或系统答案中的关键词是否出现在预期答案中

    Args:
        system_answer: 系统输出的答案
        expected: 预期答案

    Returns:
        True 表示正确，False 表示错误
    """
    if not system_answer or system_answer == "未找到相关时间信息" or system_answer == "未找到相关数量信息" or system_answer == "未找到相关地点信息":
        return False

    # 如果预期答案就是关键词，检查系统答案是否包含它
    if expected in system_answer or system_answer in expected:
        return True

    # 对于列表型答案，检查核心关键词是否匹配
    expected_keywords = expected.replace("、", "，").replace("和", "，").split("，")
    # 提取长度 > 2 的关键词
    expected_keywords = [k.strip() for k in expected_keywords if len(k.strip()) > 2]

    matched = sum(1 for kw in expected_keywords if kw in system_answer)
    # 如果超过一半的关键词匹配，视为正确
    if expected_keywords and matched / len(expected_keywords) >= 0.5:
        return True

    return False


def judge_intent(intent: str, expected_intent) -> bool:
    """支持单个期望意图或多个可接受意图。"""
    if isinstance(expected_intent, (list, tuple, set)):
        return intent in expected_intent
    return intent == expected_intent


def run_evaluation(
    test_questions: list = None,
    save_path: str = None,
) -> list:
    """
    运行完整评测流程。

    流程：
    1. 加载文档
    2. 预处理 → 构建知识片段
    3. 构建混合检索器
    4. 对每个测试问题进行问答
    5. 保存结果到 JSON 文件

    Args:
        test_questions: 测试问题列表，默认为 TEST_QUESTIONS
        save_path: 结果保存路径

    Returns:
        评测结果列表
    """
    if test_questions is None:
        test_questions = TEST_QUESTIONS

    # 加载文档
    print("=" * 60)
    print(" 中山大学人工智能学院 中文问答系统 - 评测")
    print("=" * 60)

    print("\n[1/4] 加载文档内容...")
    raw_text = load_or_fetch_document()

    print(f"\n[2/4] 预处理构建知识片段...")
    passages = build_passages(raw_text)
    print(f"     共构建 {len(passages)} 个知识片段")

    print(f"\n[3/4] 构建混合检索器...")
    retriever = HybridRetriever(passages)
    print(f"     检索器初始化完成")

    print(f"\n[4/4] 评测 {len(test_questions)} 个问题...")
    results = []
    correct_count = 0

    for item in test_questions:
        q = item["question"]
        expected = item["expected"]
        expected_intent = item.get("expected_intent", "document_qa")
        qid = item["id"]

        qa_result = answer_question(q, retriever)
        intent = qa_result["intent"]
        qtype = qa_result["question_type"]
        answer = qa_result["answer"]
        best_evidence = qa_result["evidence"]
        confidence = qa_result["confidence"]

        # 判断正确性
        intent_correct = judge_intent(intent, expected_intent)
        if intent == "document_qa":
            is_correct = intent_correct and judge_correct(answer, expected)
        else:
            is_correct = intent_correct
        if is_correct:
            correct_count += 1

        result = {
            "id": qid,
            "question": q,
            "intent": intent,
            "question_type": qtype,
            "answer": answer,
            "evidence": best_evidence,
            "confidence": confidence,
            "is_document_question": intent == "document_qa",
            "expected": expected,
            "expected_intent": expected_intent,
            "correct": is_correct,
        }
        results.append(result)

        # 打印进度
        mark = "[OK]" if is_correct else "[FAIL]"
        print(f"   [{mark}] Q{qid}: {q}")
        print(f"         意图: {intent}")
        print(f"         答案: {answer}")
        print(f"         期望: {expected}")
        print(f"         置信度: {confidence:.4f}")
        print()

    # 统计
    total = len(test_questions)
    accuracy = correct_count / total * 100
    print(f"\n{'=' * 60}")
    print(f" 评测完成: 正确 {correct_count}/{total} = {accuracy:.1f}%")
    print(f"{'=' * 60}")

    # 保存结果
    if save_path is None:
        save_path = os.path.join(
            os.path.dirname(__file__), "results", "qa_results.json"
        )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    output = {
        "system": "基于混合检索与规则抽取的中文文档问答系统",
        "target_url": "https://sai.sysu.edu.cn/basic/393",
        "total_questions": total,
        "correct_count": correct_count,
        "accuracy": round(accuracy, 2),
        "results": results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n详细结果已保存到: {save_path}")
    return results


def main():
    """CLI 入口：运行评测。"""
    run_evaluation()


if __name__ == "__main__":
    main()
