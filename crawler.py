"""
crawler.py - 网页爬取与正文提取模块

负责从目标URL爬取网页内容，使用BeautifulSoup解析HTML，
提取正文并缓存到本地文件。
"""

import os
import re
import requests
from bs4 import BeautifulSoup

# 目标网页URL
TARGET_URL = "https://sai.sysu.edu.cn/basic/393"
# 默认缓存路径（相对于项目根目录）
DEFAULT_CACHE_PATH = os.path.join(os.path.dirname(__file__), "data", "sysu_ai_intro.txt")


def fetch_webpage(url: str, timeout: int = 15) -> str:
    """
    请求网页并返回HTML文本。

    Args:
        url: 网页URL
        timeout: 超时时间（秒）

    Returns:
        HTML文本

    Raises:
        requests.RequestException: 请求失败时抛出
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(url, headers=headers, timeout=timeout)
    response.encoding = "utf-8"
    response.raise_for_status()
    return response.text


def extract_main_text(html: str) -> str:
    """
    从HTML中提取网页正文内容。

    处理步骤：
    1. 使用BeautifulSoup解析HTML
    2. 移除脚本、样式、导航栏、页脚等无关元素
    3. 定位正文区域，提取纯文本
    4. 清洗多余空白字符

    Args:
        html: HTML文本

    Returns:
        提取并清洗后的正文文本
    """
    soup = BeautifulSoup(html, "html.parser")

    # 移除不需要的标签
    for tag in soup(["script", "style", "nav", "footer", "noscript", "header"]):
        tag.decompose()

    # 尝试多种选择器定位正文区域
    content = None
    selectors = [
        ".field--name-body",
        ".node__content",
        ".node-content",
        "article",
        "main",
        "#content",
        ".content",
        ".clearfix",
    ]
    for selector in selectors:
        content = soup.select_one(selector)
        if content and len(content.get_text(strip=True)) > 100:
            break

    # 如果未找到正文区域，退而求其次取body内容
    if not content:
        content = soup.find("body")

    if content:
        text = content.get_text(separator="\n")
    else:
        text = soup.get_text(separator="\n")

    # 清洗文本
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if line:
            lines.append(line)

    return "\n".join(lines)


def load_or_fetch_document(
    url: str = TARGET_URL,
    cache_path: str = DEFAULT_CACHE_PATH,
) -> str:
    """
    优先从缓存读取文档，若缓存不存在则爬取网页并保存到缓存。

    Args:
        url: 网页URL
        cache_path: 本地缓存文件路径

    Returns:
        文档正文文本
    """
    # 如果缓存文件存在，直接读取
    if os.path.exists(cache_path):
        print(f"[crawler] 从本地缓存读取: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            return f.read()

    # 否则爬取网页
    print(f"[crawler] 正在爬取网页: {url}")
    try:
        html = fetch_webpage(url)
        text = extract_main_text(html)
    except Exception as e:
        print(f"[crawler] 网页爬取失败: {e}")
        raise RuntimeError(
            f"无法访问网页 {url}，请手动将网页正文保存到 {cache_path}"
        ) from e

    # 保存到缓存
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"[crawler] 网页内容已缓存到: {cache_path}")
    return text


if __name__ == "__main__":
    # 测试：爬取并打印正文预览
    text = load_or_fetch_document()
    lines = text.strip().split("\n")
    for i, line in enumerate(lines[:20], 1):
        print(f"{i:3d}: {line[:120]}")
