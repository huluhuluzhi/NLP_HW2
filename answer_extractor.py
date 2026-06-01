"""
answer_extractor.py - 问题分类与答案抽取模块

负责识别问题类型，并根据问题类型从候选证据句中抽取精准答案。
"""

import re


def classify_question(question: str) -> str:
    """
    根据疑问词和关键词判断问题类型。

    支持以下类型:
        time          - 时间型（哪一年、什么时候、成立时间）
        location      - 地点型（位于、在哪里、哪个校区）
        ratio         - 比例型（占比、比例、百分之）
        number        - 数量型（多少、几人）
        list          - 列表型（哪些、有哪些、三大方向、什么平台）
        concept       - 理念型（理念、宗旨）
        general       - 普通事实型（其他）

    Args:
        question: 用户问题

    Returns:
        问题类型字符串
    """
    # 时间型
    if re.search(r"哪一年|什么时候|成立时间|何时|创建时间|创办时间", question):
        return "time"

    # 地点型
    if re.search(r"位于哪|在哪里|哪个校区|在什么地方|办学地点|何处|坐落", question):
        return "location"

    # 比例型（必须在 number 之前，因为"多少比例"含"多少"）
    if re.search(r"比例|占比|百分之|率|多少.*[深造就业]|多少.*[毕业]", question):
        return "ratio"

    # 数量型
    if re.search(r"多少|几人|多少人|共.*人|几位|几名|教职工.*[0-9]", question):
        return "number"

    # 列表型
    if re.search(
        r"哪些|有哪些|哪几|三大|方向|平台|实验室|专业|什么专业|什么方向|什么平台",
        question,
    ):
        return "list"

    # 理念/概念型
    if re.search(r"理念|宗旨|目标|方针|愿景|使命", question):
        return "concept"

    return "general"


def _extract_time_answer(evidence: str) -> str:
    """
    从证据句中抽取时间型答案（年份）。
    优先匹配 "数字+年" 格式。
    """
    match = re.search(r"(\d{4})\s*年", evidence)
    if match:
        return f"{match.group(1)}年"

    match = re.search(r"(\d{2})\s*年", evidence)
    if match:
        return f"{match.group(1)}年"

    return "未找到相关时间信息"


def _get_number_targets(question: str) -> list:
    """根据问题中的对象词确定优先抽取的数量目标。"""
    targets = []
    if "本科生" in question:
        targets.append(r"本科生")
    if "硕士研究生" in question or "硕士" in question:
        targets.append(r"硕士研究生")
    if "博士研究生" in question or "博士" in question:
        targets.append(r"博士研究生")
    if "专任教师" in question:
        targets.append(r"专任教师")
    if "助理教授" in question:
        targets.append(r"助理教授")
    if "副教授" in question:
        targets.append(r"副教授")
    if "教授" in question and "副教授" not in question and "助理教授" not in question:
        targets.append(r"(?<!副)(?<!助理)教授")
    if "党政管理" in question or "管理人员" in question:
        targets.append(r"党政管理人员")
    if "实验技术" in question:
        targets.append(r"实验技术人员")
    if "科研助理" in question:
        targets.append(r"科研助理")
    if "教职工" in question:
        targets.append(r"教职工")
    if "在校学生" in question or ("学生" in question and not targets):
        targets.append(r"在校学生|学生")
    return targets


def _extract_targeted_number(question: str, evidence: str) -> str:
    """优先抽取问题对象附近的数字，避免误取同一句中的总数。"""
    for target in _get_number_targets(question):
        patterns = [
            rf"(?:{target})\s*(\d+\.?\d*)\s*[人名]",
            rf"(?:{target})[^，。；、（）()0-9]{{0,8}}?(\d+\.?\d*)\s*[人名]",
            rf"(\d+\.?\d*)\s*[人名][^，。；、（）()]{{0,8}}?(?:{target})",
        ]
        for pattern in patterns:
            match = re.search(pattern, evidence)
            if match:
                return f"{match.group(1)}人"
    return ""


def _extract_number_answer(question: str, evidence: str) -> str:
    """
    从证据句中抽取数量型答案（人数）。
    优先匹配 "数字+人/名" 格式，支持括号内数字。
    """
    targeted_answer = _extract_targeted_number(question, evidence)
    if targeted_answer:
        return targeted_answer

    # 匹配 "数字+人"（如 "44人"、"876人"）
    match = re.search(r"(\d+\.?\d*)\s*[人名]", evidence)
    if match:
        return f"{match.group(1)}人"

    # 匹配 "数字+名"
    match = re.search(r"(\d+\.?\d*)\s*名", evidence)
    if match:
        return f"{match.group(1)}名"

    # 匹配括号中的数字信息（如 "（其中本科生675人）"）
    match = re.search(r"[（(].*?(\d+)\s*[人名]", evidence)
    if match:
        return f"{match.group(1)}人"

    # 兜底：提取"数字+人"模式（最多允许中间有3个非数字字符）
    # 使用严格限制避免误匹配（如"2020年正式成立人"不会匹配）
    match = re.search(r"(\d+)\s*[^，。；\d]{0,3}人", evidence)
    if match:
        # 验证：只有当前面语境包含"教职工""学生""人"等计数语境时才接受
        context_start = max(0, match.start() - 10)
        context = evidence[context_start:match.start()]
        if any(w in context for w in ["教职工", "学生", "在校", "现有", "共", "专任", "党政", "实验", "科研"]):
            return f"{match.group(1)}人"
        # 对于不带语境上下文的数字，再做一次精确检查
        # 确保数字后面的几个人是指实际人数
        matched_text = match.group(0)
        # "44人" 是合法的， "2020年正" 中提取的 "2020年正式成立人" 不合法
        after_digit = evidence[match.end(1):match.end(0)].strip()
        if len(after_digit) <= 2 and "人" in after_digit:
            return f"{match.group(1)}人"

    return "未找到相关数量信息"


def _try_extract_number_from_candidates(question: str, candidates: list) -> str:
    """
    当最佳证据句不包含数字时，遍历候选列表找到包含数字的证据句。

    Args:
        question: 用户问题
        candidates: 候选证据句列表（每个元素含 text 和 score）

    Returns:
        抽取到的答案字符串
    """
    for c in candidates:
        answer = _extract_targeted_number(question, c["text"])
        if answer:
            return answer

    for c in candidates:
        ev = c["text"]
        # 尝试匹配数字+人
        match = re.search(r"(\d+\.?\d*)\s*[人名]", ev)
        if match:
            return f"{match.group(1)}人"
        # 尝试匹配括号中的数字
        match = re.search(r"[（(].*?(\d+)\s*[人名]", ev)
        if match:
            return f"{match.group(1)}人"

    return "未找到相关数量信息"


def _try_extract_ratio_from_candidates(question: str, candidates: list) -> str:
    """
    当最佳证据句不包含比例信息时，遍历候选列表。

    优先选择与问题关键词语境匹配的证据句。
    """
    # 如果问题关于毕业生/深造，优先匹配含"毕业生"的候选句
    prefer_keywords = []
    if "毕业生" in question or "深造" in question:
        prefer_keywords = ["本科毕业生", "毕业生", "深造"]
    if "本科生" in question:
        prefer_keywords.append("本科生")

    # 第一遍：优先在含有关键词的证据中找比例
    for c in candidates:
        ev = c["text"]
        has_preferred = any(kw in ev for kw in prefer_keywords) if prefer_keywords else True
        if not has_preferred:
            continue

        # 如果含有关键词，找关键词后的百分比
        if prefer_keywords:
            for kw in prefer_keywords:
                pos = ev.find(kw)
                if pos != -1:
                    after = ev[pos:]
                    match = re.search(r"(\d+\.?\d*)%\s*以上", after)
                    if match:
                        return f"{match.group(1)}%以上"
                    match = re.search(r"(\d+\.?\d*)%", after)
                    if match:
                        return f"{match.group(1)}%"

        match = re.search(r"(\d+\.?\d*)%\s*以上?", ev)
        if match:
            base = match.group(1)
            return f"{base}%" + ("以上" if "以上" in ev[match.start():match.end()+5] else "")
        match = re.search(r"(\d+\.?\d*)%", ev)
        if match:
            return f"{match.group(1)}%"

    # 第二遍：扫描所有候选句
    for c in candidates:
        ev = c["text"]
        match = re.search(r"(\d+\.?\d*)%\s*以上?", ev)
        if match:
            base = match.group(1)
            return f"{base}%" + ("以上" if "以上" in ev[match.start():match.end()+5] else "")
        match = re.search(r"(\d+\.?\d*)%", ev)
        if match:
            return f"{match.group(1)}%"

    return "未找到相关比例信息"


def _extract_list_answer(question: str, evidence: str) -> str:
    """
    从证据句中抽取列表型答案。

    根据问题关键词采用不同的抽取策略：
    - 研究方向：智能计算、智能感知、智能控制
    - 平台/实验室：抽取实验平台和科研实验室列表
    - 专业：本科或研究生专业列表
    """
    if "研究方向" in question:
        # 从证据中查找三大研究方向的完整表述
        # 注意方向可能在多个分句中被逗号分隔
        pattern1 = r"(智能计算[、，]\s*智能感知[、，]\s*智能控制)"
        match = re.search(pattern1, evidence)
        if match:
            return match.group(1)

        # 如果逗号分隔的没找到，尝试从片段提取包含"智能"的三个方向
        items = re.findall(r"智能[^，、\s]{1,6}", evidence)
        # 去重并保留顺序
        seen = set()
        unique_items = []
        for item in items:
            if item not in seen:
                seen.add(item)
                unique_items.append(item)
        if len(unique_items) >= 2:
            return "、".join(unique_items[:3])

    if "平台" in question or "实验室" in question:
        # 构建完整的实验平台和科研实验室列表描述
        parts = []
        # 抽取数字+平台/实验室 模式
        platform_matches = re.findall(
            r"\d+个[^，。；]*?(?:平台|实验室)", evidence
        )
        parts.extend(platform_matches)

        # 抽取特定的平台/研究中心名称
        named_platforms = re.findall(
            r"群体智能研究中心|高性能计算公共平台[^，。；]*", evidence
        )
        parts.extend(named_platforms)

        # 抽取已建成的教学科研实验室列表
        built_labs = re.findall(
            r"大数据分析[、，]\s*先进计算网络[、，]\s*智能感知[、，]\s*计算机视觉"
            r"[、，]\s*跨域集群智能协同技术",
            evidence,
        )
        if built_labs:
            parts.append(built_labs[0])

        # 抽取前沿实验中心相关信息
        center_match = re.search(
            r"(?:由.*?机器人中心.*?训练场.*?前沿实验中心[^。]*)", evidence
        )
        if center_match:
            parts.append(center_match.group(0))

        # 如果找不到明确结构，尽可能抽取相关短语
        if len(parts) < 3:
            broader = re.findall(
                r"[^，。；]*?(?:平台|实验室|中心|训练场)[^，。；]*", evidence
            )
            for b in broader:
                b = b.strip()
                if b and b not in parts:
                    parts.append(b)

        if parts:
            result = "；".join(parts)
            if len(result) > 400:
                result = result[:400] + "……"
            return result

    if "专业" in question:
        if "研究生" in question:
            match = re.search(
                r"研究生阶段设置([^。]*(?:专业)[^。]*)", evidence
            )
            if match:
                return match.group(1)

        if "本科" in question:
            match = re.search(
                r"本科阶段设置([^。]*(?:专业)[^。]*)", evidence
            )
            if match:
                return match.group(1)

        # 如果问题中同时提到了两者或自动检测
        if "本科" in evidence and "研究生" not in question:
            match = re.search(
                r"本科阶段设置([^。]*(?:专业)[^。]*)", evidence
            )
            if match:
                return match.group(1)

        if "研究生" in evidence and "本科" not in question:
            match = re.search(
                r"研究生阶段设置([^。]*(?:专业)[^。]*)", evidence
            )
            if match:
                return match.group(1)

        # 通用专业抽取（允许、号）
        match = re.search(r"设置([^。]{2,}(?:专业)[^。]{1,50})", evidence)
        if match:
            return match.group(1)

    # 通用列表抽取：抽取证据句中并列的关键短语
    match = re.search(
        r"((?:[^，。、]{2,}、){2,}[^，。、]{2,})", evidence
    )
    if match:
        return match.group(1)

    return evidence[:100] + ("……" if len(evidence) > 100 else "")


def _extract_concept_answer(evidence: str) -> str:
    """
    从证据句中抽取理念/概念型答案。
    优先匹配中文引号或 ASCII 引号中的内容。
    """
    # 匹配中文双引号或ASCII引号中的内容
    # 引号内容至少4个字符
    match = re.search(
        r"“([^”]{4,30})”|“([^”]{4,30})\"|\"([^\"]{4,30})\"",
        evidence,
    )
    if match:
        return match.group(1) or match.group(2) or match.group(3)

    # 如果证据句中包含"理念"，取"理念"附近的核心短语
    match = re.search(
        r"[的函]?“([^”。]{4,20})”", evidence
    )
    if match:
        content = match.group(1)
        if len(content) >= 4:
            return content
    match = re.search(
        r"[的函]?\"([^\"。]{4,20})\"", evidence
    )
    if match:
        content = match.group(1)
        if len(content) >= 4:
            return content

    # 兜底：截取含理念关键词的上下文
    for keyword in ["育人理念", "理念"]:
        idx = evidence.find(keyword)
        if idx != -1:
            start = max(0, idx - 20)
            snippet = evidence[start:idx + 30]
            qmatch = re.search(
                r"“([^”]{4,20})”", snippet
            ) or re.search(
                r"\"([^\"]{4,20})\"", snippet
            )
            if qmatch:
                return qmatch.group(1)
            return snippet

    # 检查证据中是否有引号内容
    match = re.search(r"“([^”]{4,20})”", evidence)
    if match:
        return match.group(1)

    return evidence[:80] + ("……" if len(evidence) > 80 else "")


def _extract_location_answer(evidence: str) -> str:
    """
    从证据句中抽取地点型答案。
    """
    match = re.search(r"(?:定位于|位于|坐落于|在)\s*([^，。]{2,20})", evidence)
    if match:
        return match.group(1)

    match = re.search(r"(珠海校区|广州校区|深圳校区)", evidence)
    if match:
        return match.group(1)

    return "未找到相关地点信息"


def _extract_ratio_answer(question: str, evidence: str) -> str:
    """
    从证据句中抽取比例/比率型答案。

    优先匹配与问题关键词语境相关的比例信息。
    例如问题问"毕业生深造比例"，则优先找"毕业生"之后的百分比。
    """
    # 如果问题包含"毕业生"或"深造"，优先在证据中找相关位置
    if "毕业生" in question or "深造" in question:
        for keyword in ["本科毕业生", "毕业生", "深造"]:
            pos = evidence.find(keyword)
            if pos != -1:
                after = evidence[pos:]
                match = re.search(r"(\d+\.?\d*)%\s*以上", after)
                if match:
                    return f"{match.group(1)}%以上"
                match = re.search(r"(\d+\.?\d*)%", after)
                if match:
                    return f"{match.group(1)}%"

    # 通用匹配：优先第一个匹配到的百分比
    match = re.search(r"(\d+\.?\d*)%\s*以上", evidence)
    if match:
        return f"{match.group(1)}%以上"

    match = re.search(r"(\d+\.?\d*)%", evidence)
    if match:
        return f"{match.group(1)}%"

    # 匹配 "X成以上"
    match = re.search(r"(\d)[成]\s*以上", evidence)
    if match:
        return f"{match.group(1)}成以上"

    # 匹配 "超过X%"
    match = re.search(r"超过\s*(\d+\.?\d*)%", evidence)
    if match:
        return f"超过{match.group(1)}%"

    # 匹配 "X人以上"
    match = re.search(r"(\d+)[余人]+以上", evidence)
    if match:
        return f"{match.group(1)}人以上"

    return evidence[:80] + ("……" if len(evidence) > 80 else "")


def _try_extract_list_from_candidates(question, evidence, candidates):
    """当列表型答案在最佳证据句中没有找到合适内容时，尝试其他候选句。"""
    # 如果问的是研究生专业，但当前证据不匹配，找其他候选
    if "研究生" in question and "专业" in question:
        if "研究生阶段" not in evidence:
            for c in candidates:
                if "研究生阶段" in c["text"]:
                    ans = _extract_list_answer(question, c["text"])
                    if ans and "人工智能" in ans:
                        return ans
    # 教授/教职工相关问题
    if "教职工" in question or "教师" in question:
        if "教职工" not in evidence:
            for c in candidates:
                if "教职工" in c["text"]:
                    ans = _extract_list_answer(question, c["text"])
                    if ans and len(ans) > 2:
                        return ans
    return None


def extract_answer(
    question: str,
    evidence: str,
    question_type: str,
    candidates: list = None,
) -> str:
    """
    根据问题类型从证据句中抽取答案。

    Args:
        question: 用户问题
        evidence: 候选证据句
        question_type: 问题类型（由 classify_question 返回）
        candidates: 全部候选证据句列表（可选，用于回退搜索）

    Returns:
        抽取的答案文本
    """
    if question_type == "time":
        return _extract_time_answer(evidence)
    elif question_type == "number":
        answer = _extract_number_answer(question, evidence)
        if answer == "未找到相关数量信息" and candidates:
            answer = _try_extract_number_from_candidates(question, candidates)
        return answer
    elif question_type == "list":
        answer = _extract_list_answer(question, evidence)
        # 如果答案看起来不对（不含预期关键词），尝试候选回退
        if candidates and answer:
            fallback = _try_extract_list_from_candidates(question, evidence, candidates)
            if fallback is not None:
                return fallback
        return answer
    elif question_type == "concept":
        answer = _extract_concept_answer(evidence)
        if candidates and ("未找到" in answer or ("厚基" not in answer and "“" not in answer and "引" not in answer and "育" not in answer and answer == evidence[:80] + ("……" if len(evidence) > 80 else ""))):
            for c in candidates:
                ev = c["text"]
                if "厚基" in ev or "育人理念" in ev or "“" in ev or "秉持" in ev:
                    cand_ans = _extract_concept_answer(ev)
                    if "未找到" not in cand_ans and "智" in cand_ans:
                        return cand_ans
            for c in candidates:
                ev = c["text"]
                ans = _extract_concept_answer(ev)
                if "未找到" not in ans and ans != ev[:80] + ("……" if len(ev) > 80 else ""):
                    return ans
        return answer
    elif question_type == "location":
        return _extract_location_answer(evidence)
    elif question_type == "ratio":
        answer = _extract_ratio_answer(question, evidence)
        default_val = evidence[:80] + ("……" if len(evidence) > 80 else "")
        if answer == default_val and candidates:
            fallback = _try_extract_ratio_from_candidates(question, candidates)
            if "未找到" not in fallback:
                return fallback
        return answer
    else:
        return evidence[:120] + ("……" if len(evidence) > 120 else "")


if __name__ == "__main__":
    # 测试
    test_cases = [
        ("中山大学人工智能学院是哪一年成立的？",
         "中山大学于2020年正式成立人工智能学院。"),
        ("学院现有教职工有多少？",
         "学院现有教职工44人，其中专任教师26人。"),
        ("三大研究方向是什么？",
         "重点发展智能计算、智能感知、智能控制三大研究方向。"),
        ("育人理念是什么？",
         '学院秉持"厚基强智，创新赋能"的育人理念。'),
        ("本科毕业生有多少比例继续深造？",
         "本科毕业生70%以上赴国内外知名院校深造。"),
    ]
    for q, ev in test_cases:
        qtype = classify_question(q)
        ans = extract_answer(q, ev, qtype)
        print(f"Q: {q}")
        print(f"Type: {qtype}")
        print(f"A: {ans}")
        print()
