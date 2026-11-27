# -*- coding: utf-8 -*-
"""语料读取与句子切分。"""
import os
import re


def read_text(path):
    """按 utf-8 / gb18030 顺序尝试解码。"""
    for enc in ("utf-8", "gb18030"):
        try:
            with open(path, encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, UnicodeError):
            continue
        except OSError:
            return None
    return None


def iter_files(corpus, exts=("md", "txt")):
    """递归产出语料文件路径。"""
    if os.path.isfile(corpus):
        yield corpus
        return
    for d, _, names in os.walk(corpus):
        for n in sorted(names):
            if n.lower().endswith(tuple("." + e for e in exts)):
                yield os.path.join(d, n)


# 以句读 punctuation 或换行切句
SENT_SPLIT = re.compile(r"[^。！？；\r\n]+[。！？；]?")


def split_sentences(text):
    return SENT_SPLIT.findall(text)
