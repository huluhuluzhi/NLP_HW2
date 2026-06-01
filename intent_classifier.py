"""
intent_classifier.py - 用户意图识别与模板回复模块

本模块只使用轻量级规则，不引入预训练模型或大语言模型。
它用于在文档问答前识别问候、系统身份、能力范围和明显越界问题，
避免把非文档问题强行送入检索与答案抽取流程。
"""

import re
from typing import List


INTENT_LABELS = {
    "greeting": "问候类问题",
    "identity": "系统身份问答",
    "capability": "能力范围问答",
    "document_qa": "文档问答",
    "out_of_scope": "越界问题",
    "low_confidence": "低置信度拒答",
}


DOCUMENT_KEYWORDS = [
    "中山大学",
    "人工智能学院",
    "学院",
    "成立",
    "研究方向",
    "教职工",
    "教师",
    "学生",
    "育人理念",
    "科研平台",
    "实验平台",
    "实验室",
    "本科",
    "研究生",
    "专业",
    "珠海校区",
    "深造",
    "智能计算",
    "智能感知",
    "智能控制",
]


OUT_OF_SCOPE_KEYWORDS = [
    "天气",
    "写诗",
    "讲笑话",
    "喜欢",
    "吃什么",
    "首都",
    "翻译",
    "写代码",
    "股票",
    "电影",
    "音乐",
    "旅游",
    "酒店",
    "食堂",
    "宿舍",
    "考试答案",
    "数学题",
]


GREETING_PATTERNS = [
    r"^你?好[啊呀]?$",
    r"^您好[啊呀]?$",
    r"^hello$",
    r"^hi$",
    r"^hey$",
    r"^在吗[？?]?$",
]


IDENTITY_PATTERNS = [
    r"你是(谁|什么)",
    r"你是干什么的",
    r"这个系统是(什么|干什么的)",
    r"系统(简介|介绍|身份)",
]


CAPABILITY_PATTERNS = [
    r"你(能|可以)(做|回答|支持)什么",
    r"你有什么功能",
    r"你可以回答哪些问题",
    r"你支持什么问题",
    r"我能问你什么",
    r"能回答什么",
]


TEMPLATE_RESPONSES = {
    "greeting": (
        "你好，我是一个面向中山大学人工智能学院网页内容的中文文档问答系统，"
        "可以回答学院成立时间、研究方向、师资队伍、育人理念、科研平台等相关问题。"
    ),
    "identity": (
        "我是一个面向中山大学人工智能学院网页内容的中文文档问答系统。"
        "我的知识来源是指定网页文档，可以根据该文档回答学院成立时间、研究方向、"
        "师资队伍、育人理念、科研平台等相关问题，并返回答案、证据句和置信度。"
    ),
    "capability": (
        "你可以询问与中山大学人工智能学院介绍网页相关的问题，例如学院成立时间、"
        "三大研究方向、教职工人数、育人理念、实验平台、科研实验室、本科专业、"
        "研究生专业和学生人数等。"
    ),
    "out_of_scope": (
        "该问题可能不属于当前文档问答系统的知识范围。本系统主要回答与中山大学"
        "人工智能学院介绍网页相关的问题。你可以尝试询问学院成立时间、研究方向、"
        "师资队伍、育人理念或科研平台等内容。"
    ),
    "low_confidence": (
        "该问题在当前文档中没有找到可靠依据。为了避免无依据回答，系统不强行生成答案。"
        "请尝试询问与学院简介网页直接相关的问题。"
    ),
}


def _normalize_question(question: str) -> str:
    """去掉首尾空白并统一英文大小写，保留中文内容用于关键词判断。"""
    return re.sub(r"\s+", "", question.strip()).lower()


def _matches_any(patterns: List[str], text: str) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def has_document_keyword(question: str) -> bool:
    """判断问题是否包含当前网页文档相关关键词。"""
    return any(keyword in question for keyword in DOCUMENT_KEYWORDS)


def is_obviously_out_of_scope(question: str) -> bool:
    """
    判断明显不属于当前文档知识范围的问题。

    这里采用保守规则：只有命中明确的通用聊天、生活服务、创作或外部知识关键词时，
    才判定为越界，避免误伤普通文档问答问题。
    """
    normalized = _normalize_question(question)
    return any(keyword in normalized for keyword in OUT_OF_SCOPE_KEYWORDS)


def detect_query_intent(question: str) -> str:
    """
    识别用户问题意图。

    Returns:
        greeting / identity / capability / document_qa / out_of_scope
    """
    normalized = _normalize_question(question)
    if not normalized:
        return "out_of_scope"

    if _matches_any(GREETING_PATTERNS, normalized):
        return "greeting"

    if _matches_any(IDENTITY_PATTERNS, normalized):
        return "identity"

    if _matches_any(CAPABILITY_PATTERNS, normalized):
        return "capability"

    if is_obviously_out_of_scope(question):
        return "out_of_scope"

    if has_document_keyword(question):
        return "document_qa"

    # 无明显越界信号时交给检索流程，由低置信度阈值兜底。
    return "document_qa"


def get_template_response(intent: str) -> str:
    """根据意图返回模板回复。"""
    return TEMPLATE_RESPONSES.get(intent, TEMPLATE_RESPONSES["out_of_scope"])
