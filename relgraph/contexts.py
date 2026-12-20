"""基于词典位置的局部上下文。模式边界由概念位置和标点决定。"""
import re
from typing import NamedTuple

_BOUNDARY = re.compile(r"[，,。！？!?；;：:\r\n]+")


class Context(NamedTuple):
    left: str
    right: str
    prefix: str
    gap: str
    suffix: str

    @property
    def template(self):
        # 转义分隔符，保证不同槽位的文本不会碰撞。
        def escape(s):
            return s.replace("\\", "\\\\").replace("…", "\\…").replace("⋯", "\\⋯")
        prefix = escape(self.prefix) + "⋯" if self.prefix else ""
        suffix = "…" + escape(self.suffix) if self.suffix else ""
        return prefix + escape(self.gap) + suffix


def normalize(text):
    return " ".join(text.split())


def _clause(text, matcher):
    spans = matcher.find_spans(text)
    for i, (start, end, a) in enumerate(spans[:-1]):
        j = i + 1
        # 关系词本身也可能入词典，如 [人员][申请][救助]。
        if (j + 1 < len(spans) and not text[end:spans[j][0]].strip()
                and end <= spans[j][0] and spans[j][1] <= spans[j+1][0]
                and not text[spans[j][1]:spans[j+1][0]].strip()):
            j += 1
        right, stop, b = spans[j]
        if right <= end or a == b:
            continue
        gap = normalize(text[end:right])
        if not any(ch.isalnum() for ch in gap):
            continue
        before = spans[i-1][1] if i else 0
        after = spans[j+1][0] if j+1 < len(spans) else len(text)
        yield Context(a, b, normalize(text[before:start]), gap, normalize(text[stop:after]))


def contexts(sentence, matcher):
    start = 0
    for boundary in _BOUNDARY.finditer(sentence):
        if not set(boundary[0]).intersection("？?"):
            yield from _clause(sentence[start:boundary.start()], matcher)
        start = boundary.end()
    if start < len(sentence):
        yield from _clause(sentence[start:], matcher)
