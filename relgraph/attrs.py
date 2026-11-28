# -*- coding: utf-8 -*-
"""概念属性抽取: 属性是挂在单个概念节点上的键值对(与概念间的关系边互补)。

四个来源:
  ① 文档内 key:value 行 / markdown 表格行 —— 归属该文档的主题概念(办事指南类文档是富矿)
  ② C的A是/为/：V                          —— 句内显式属性
  ③ C是指V                                 —— 定义属性
  ④ C(的A)为/是/不低于/不超过/按 V+单位      —— 数值型属性(元/%/倍/岁/天)

输出结构: {概念: [{"attr": 槽位, "value": 值, "freq": 次数, "evidence": [...]}]}
"""
import re
from collections import Counter, defaultdict

from .textutil import iter_files, read_text

# ① key:value 行 / 表格行
KEY_FULL = re.compile(r"[一-鿿][一-鿿A-Za-z]{1,11}")   # 属性名: 汉字开头, 2~12 字
KV_BAD_VALUE = re.compile(r"^[\d\s.%％-]+$")           # 纯数字/符号的值不要


def _is_key(k):
    return bool(KEY_FULL.fullmatch(k))


def _kv_from_line(line):
    """从一行提取 (key, value): 支持 K：V、| K | V |、**K**：V。失败返回 None。"""
    s = line.strip().replace("**", "").replace("__", "")
    if not s:
        return None
    if s.startswith("|") and s.endswith("|"):           # markdown 表格行
        cells = [c.strip() for c in s.strip("|").split("|")]
        cells = [c for c in cells if c]
        if len(cells) >= 2 and _is_key(cells[0]) and not _is_key(cells[1]):
            return cells[0], cells[1]
        return None
    m = re.match(r"^[【\[]?([^\s：:]{2,12}?)[】\]]?\s*[：:]\s*(.{2,150}?)\s*$", s)
    if m and _is_key(m.group(1)) and not KV_BAD_VALUE.match(m.group(2)):
        return m.group(1), m.group(2)
    return None


def _norm_value(v, cap=120):
    v = re.sub(r"\s+", " ", v).strip(" ，。；：、\"'“”")
    return v[:cap]


def extract_attributes(corpus, matcher, exts=("md", "txt"), evidence_cap=2):
    """全语料属性抽取。返回 {concept: [ {attr, value, freq, evidence}, ... ]}"""
    store = defaultdict(Counter)      # (concept, attr) -> Counter(值)
    evid = defaultdict(list)          # (concept, attr, value) -> [证据]

    def put(c, a, v, ev):
        v = _norm_value(v)
        if len(v) < 2:
            return
        store[(c, a)][v] += 1
        key3 = (c, a, v)
        if len(evid[key3]) < evidence_cap:
            evid[key3].append(ev)

    for path in iter_files(corpus, exts):
        text = read_text(path)
        if not text:
            continue
        doc_name = path.split("\\")[-1].split("/")[-1]
        lines = [l for l in text.splitlines() if l.strip()]

        # 文档主题概念 = 文档内出现次数最多的概念(用于 ① 的归属)
        doc_counter = Counter()
        line_concepts = []
        for line in lines:
            found = matcher.find(line)
            line_concepts.append(found)
            doc_counter.update(found)
        if not doc_counter:
            continue
        doc_concept = doc_counter.most_common(1)[0][0]

        for line, found in zip(lines, line_concepts):
            # ① 文档内 key:value / 表格行 -> 文档主题概念
            kv = _kv_from_line(line)
            if kv:
                put(doc_concept, kv[0], kv[1], doc_name)

            # ②③④ 句内模式: 用 find_spans(嵌套已剔除), 位置精准
            for s, e, c in matcher.find_spans(line):
                rest = line[e:]
                # ② C的A是/为/分为/作为V (复合终止词优先匹配, 避免"形式分为…"的属性名残留"分")
                m = re.match(r"的?([一-鿿]{2,8}?)(?:分为|称为|作为|是|为|：|:)([^。；，]{2,80})", rest)
                if m and not rest.startswith("是指") and "？" not in m.group(2) and "?" not in m.group(2):
                    put(c, m.group(1), m.group(2), line.strip()[:80])
                # ③ C是指V
                if rest.startswith("是指"):
                    v = re.split(r"[。；]", rest[len("是指"):])[0]
                    put(c, "定义", v, line.strip()[:80])
                # ④ 数值型: C(的A)? (为|是|不低于|...) V+单位
                m = re.match(r"(?:的([一-鿿]{2,6}))?(?:为|是|不低于|不高于|不超过|按照|按|达到)"
                             r"([^。；，]{0,40}?(?:元|％|%|倍|岁|个工作日|日|天))", rest)
                if m:
                    put(c, m.group(1) or "数值", m.group(2), line.strip()[:80])

    # 汇总: 每个 (概念, 槽位) 下按频次排值
    out = defaultdict(list)
    for (c, a), vals in store.items():
        for v, n in vals.most_common():
            out[c].append({"attr": a, "value": v, "freq": n,
                           "evidence": evid[(c, a, v)]})
    for c in out:
        out[c].sort(key=lambda r: -r["freq"])
    return dict(out)
