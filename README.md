# 中山大学人工智能学院 · 中文文档问答系统

基于混合检索与规则抽取的中文文档问答系统，面向中山大学人工智能学院官网简介页面，实现自然语言问答功能。

## 项目简介

本项目综合运用自然语言处理技术，针对单篇中文网页文档构建问答系统。系统采用**"检索—排序—抽取"**流水线框架：

1. 网页爬取与正文提取
2. 中文文本清洗、分句与分词
3. 构建文档知识片段
4. 用户意图识别与越界问题处理
5. 问题类型识别
6. **混合检索**（TF-IDF + 关键词覆盖率 + 领域关键词加权）
7. **规则答案抽取**（按问题类型定向抽取）

## 环境配置

### 系统要求

- Python 3.8+
- Windows / macOS / Linux

### 安装依赖

```bash
pip install -r requirements.txt
```

依赖列表：requests, beautifulsoup4, jieba, scikit-learn, numpy, pandas

## 运行方法

### 交互式问答

```bash
python main.py
```

启动后在提示符下输入问题即可得到答案。输入 `exit` 退出。

示例：

```
请输入问题：中山大学人工智能学院是哪一年成立的？
答案：2020年
证据句：中山大学于2020年正式成立人工智能学院。
置信度：0.92
```

### 批量评测

```bash
python evaluator.py
```

自动测试 16 个预定义问题，输出评测结果并保存到 `results/qa_results.json`。

## 文件结构

```
HW2_QA/
├── main.py                # 主程序入口，交互式问答
├── crawler.py             # 网页爬取与正文提取模块
├── preprocess.py          # 文本清洗、分句、分词模块
├── retriever.py           # 混合检索模块（TF-IDF + 关键词 + 领域加权）
├── answer_extractor.py    # 问题分类与答案抽取模块
├── intent_classifier.py   # 用户意图识别、越界判断与模板回复模块
├── evaluator.py           # 评测模块（预设16个测试问题）
├── data/
│   └── sysu_ai_intro.txt  # 缓存的目标网页正文
├── results/
│   └── qa_results.json    # 评测结果（JSON格式）
├── requirements.txt       # Python 依赖列表
└── README.md              # 本文件
```

## 模块说明

### crawler.py
- `fetch_webpage(url)` — 请求网页 HTML
- `extract_main_text(html)` — 解析并提取正文
- `load_or_fetch_document()` — 优先读取本地缓存，失败则爬取

### preprocess.py
- `clean_text(text)` — 去除多余空白、标点、非中英文字符
- `split_sentences(text)` — 按句号/问号等切分句子，处理长句
- `tokenize(text)` — jieba 中文分词，过滤停用词
- `build_passages(text)` — 构建知识片段列表（id, text, tokens）

### retriever.py
- `HybridRetriever` 类 — 混合检索器
  - TF-IDF 余弦相似度（scikit-learn）
  - 关键词覆盖率
  - 领域关键词加权（根据问题类型定向加分）
  - 混合公式：`score = 0.6×TFIDF + 0.3×Keyword + 0.1×Domain`

### answer_extractor.py
- `classify_question(question)` — 识别 7 种问题类型
- `extract_answer(question, evidence, type)` — 按类型抽取答案

### intent_classifier.py
- `detect_query_intent(question)` — 识别问候、身份、能力范围、文档问答或越界问题
- `is_obviously_out_of_scope(question)` — 基于保守关键词规则判断明显越界问题
- `get_template_response(intent)` — 为问候、身份、能力范围和越界问题返回模板回复

### evaluator.py
- 16 个预定义测试问题
- 自动评测并计算准确率
- 结果保存为 JSON

## 越界问题处理与系统边界

本系统是面向指定网页文档的中文问答系统，并不是通用聊天机器人。系统主要回答与中山大学人工智能学院介绍网页相关的问题，例如学院成立时间、研究方向、师资队伍、育人理念、科研平台、专业设置和学生人数等。

对于系统身份类、问候类和能力范围类问题，系统采用模板化回复，说明自身定位、可回答范围和知识来源。对于明显与文档无关的问题，例如天气、写诗、翻译、股票、旅游、酒店、食堂等，系统会拒绝强行从文档中抽取答案，并提示用户当前问题不属于文档知识范围。

对于进入文档问答流程但检索置信度过低的问题，系统设置 `CONFIDENCE_THRESHOLD = 0.30`。当最高候选证据句得分低于阈值时，系统认为当前文档中没有可靠依据，并返回低置信度拒答提示，以减少无依据回答。

## 技术要点

1. **不硬编码答案** — 所有答案从文档中动态检索和抽取
2. **混合检索** — 融合向量空间模型与关键词匹配，提升鲁棒性
3. **类型化抽取** — 不同问题类型使用不同的抽取策略
4. **可复现** — 依赖轻量，无需 GPU，运行快速

## 示例输出

| # | 问题 | 答案 |
|---|------|------|
| 1 | 中山大学人工智能学院是哪一年成立的？ | 2020年 |
| 2 | 三大研究方向是什么？ | 智能计算、智能感知、智能控制 |
| 3 | 现有教职工有多少？ | 44人 |
| 4 | 育人理念是什么？ | 厚基强智，创新赋能 |
| 5 | 实验平台和科研实验室有哪些？ | 2个国家级科研平台、3个省部级实验室…… |
| 6 | 位于哪个校区办学？ | 珠海校区 |
| 7 | 目前有多少在校学生？ | 876人 |
| 8 | 本科阶段设置了什么专业？ | 人工智能专业 |
| 9 | 研究生阶段设置了哪些专业？ | 计算机科学与技术、控制科学与工程和人工智能 |
| 10 | 本科毕业生有多少比例继续深造？ | 70%以上 |
