"""
main.py - 主程序入口

提供命令行交互式问答功能。
用户输入问题，系统输出答案、证据句和置信度。
"""

import sys
import os

# 确保当前目录在 module 搜索路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from crawler import load_or_fetch_document
from preprocess import build_passages
from retriever import HybridRetriever
from answer_extractor import classify_question, extract_answer
from intent_classifier import (
    INTENT_LABELS,
    detect_query_intent,
    get_template_response,
)


CONFIDENCE_THRESHOLD = 0.30


def print_banner():
    """打印欢迎信息。"""
    banner = r"""
╔══════════════════════════════════════════════════════════╗
║     中山大学人工智能学院 · 中文文档问答系统              ║
║     基于混合检索与规则抽取的 QA 系统                    ║
╚══════════════════════════════════════════════════════════╝
"""
    print(banner)


def answer_document_question(question: str, retriever: HybridRetriever) -> dict:
    """执行原有文档问答流程，并增加低置信度拒答。"""
    qtype = classify_question(question)

    top_k = 5 if ("平台" in question or "实验室" in question) else 3
    candidates = retriever.retrieve(question, top_k=top_k)

    if not candidates:
        return {
            "intent": "low_confidence",
            "question_type": qtype,
            "answer": get_template_response("low_confidence"),
            "evidence": "",
            "confidence": 0.0,
            "candidates": [],
            "is_document_question": False,
        }

    best_evidence = candidates[0]["text"]
    best_score = candidates[0]["score"]
    confidence = round(min(1.0, best_score * 1.2), 4)

    if best_score < CONFIDENCE_THRESHOLD:
        return {
            "intent": "low_confidence",
            "question_type": qtype,
            "answer": get_template_response("low_confidence"),
            "evidence": best_evidence,
            "confidence": confidence,
            "candidates": candidates,
            "is_document_question": False,
        }

    answer_evidence = best_evidence
    if qtype == "list" and len(candidates) > 1:
        if "平台" in question or "实验室" in question:
            combined = " ".join([c["text"] for c in candidates])
            answer = extract_answer(question, combined, qtype, candidates=candidates)
            answer_evidence = combined
        else:
            answer = extract_answer(question, best_evidence, qtype, candidates=candidates)
    else:
        answer = extract_answer(question, best_evidence, qtype, candidates=candidates)

    if answer and "未找到" not in answer and answer not in answer_evidence:
        for candidate in candidates:
            if answer in candidate["text"]:
                answer_evidence = candidate["text"]
                break

    return {
        "intent": "document_qa",
        "question_type": qtype,
        "answer": answer,
        "evidence": answer_evidence,
        "confidence": confidence,
        "candidates": candidates,
        "is_document_question": True,
    }


def answer_question(question: str, retriever: HybridRetriever) -> dict:
    """先识别交互意图，再决定是否进入文档问答流程。"""
    intent = detect_query_intent(question)
    if intent in ("greeting", "identity", "capability", "out_of_scope"):
        return {
            "intent": intent,
            "question_type": intent,
            "answer": get_template_response(intent),
            "evidence": "",
            "confidence": 1.0,
            "candidates": [],
            "is_document_question": False,
        }

    return answer_document_question(question, retriever)


def main():
    """
    主函数：初始化系统，进入交互问答循环。

    流程：
    1. 加载文档 → 2. 预处理构建知识片段 → 3. 构建检索器 → 4. 交互问答
    """
    print_banner()

    print("[1/3] 加载文档内容...")
    try:
        raw_text = load_or_fetch_document()
    except RuntimeError as e:
        print(f"错误: {e}")
        sys.exit(1)

    print("[2/3] 预处理并构建知识片段...")
    passages = build_passages(raw_text)
    print(f"      共构建 {len(passages)} 个知识片段")

    print("[3/3] 构建混合检索器...")
    retriever = HybridRetriever(passages)
    print("      检索器初始化完成\n")

    print("=" * 60)
    print(" 系统就绪！请输入您的问题（输入 exit 退出）")
    print(" 示例：中山大学人工智能学院是哪一年成立的？")
    print("=" * 60)

    # 交互问答循环
    while True:
        try:
            question = input("\n请输入问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n再见！")
            break

        if not question:
            continue

        if question.lower() in ("exit", "quit", "退出"):
            print("再见！")
            break

        # ---- 问答流程 ----
        result = answer_question(question, retriever)
        intent = result["intent"]
        candidates = result["candidates"]
        print(f"[意图类型] {intent}")

        if intent != "document_qa":
            print(f"\n回答：{result['answer']}")
            print(f"类型：{INTENT_LABELS.get(intent, intent)}")
            if intent == "low_confidence":
                print(f"置信度：{result['confidence']:.4f}")
            continue

        # ---- 输出结果 ----
        print(f"[问题类型] {result['question_type']}")
        print(f"\n答案：{result['answer']}")
        print(f"证据句：{result['evidence']}")
        print(f"置信度：{result['confidence']:.4f}")


if __name__ == "__main__":
    main()
