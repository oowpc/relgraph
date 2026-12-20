"""从键值行、双列表格和概念后的显式谓词抽取属性。"""
import re
from collections import Counter, defaultdict
from pathlib import Path

from .textutil import iter_files, read_text, split_sentences

# 只有隐式数量需要识别单位。词法表不再把厘米、公斤等映射成人体属性。
_NUMBER = r"[+−-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+|[零〇一二三四五六七八九十百千万亿两]+)"
_UNIT = (r"(?:周岁|岁|厘米|平方米|公里|米|公斤|斤|万元|元|分|倍|年|个月|个工作日|天|日|小时"
         r"|[%％‰℃°]|[A-Za-zµμΩ°]+(?:[/·][A-Za-zµμΩ]+)*[²³]?)")
_MEASURE = re.compile(rf"({_NUMBER})\s*({_UNIT})(?:了)?$")
_PREDICATE = re.compile(r"分为|称为|作为|不低于|不高于|不超过|达到|^按照|为|是|^按|：|:")
_TABLE_SEPARATOR = re.compile(r":?-+:?")
_COLON = re.compile(r"[:：]")


def _key(text):
    key = text.strip().strip("【】[]").strip()
    if key and key[0].isalpha() and all(c.isalnum() or c in " _-/" for c in key):
        return key
    return None


def _cells(line):
    if "|" not in line:
        return None
    parts = line.strip().removeprefix("|").removesuffix("|").split("|")
    if len(parts) == 2:
        return [part.strip() for part in parts]
    return None


def _kv_from_line(line):
    """保留单字、纯数字和文本值。表头由调用者根据下一行结构判断。"""
    cells = _cells(line)
    if cells is None:
        cells = _COLON.split(line, maxsplit=1)
    if len(cells) == 2:
        key = _key(cells[0])
        if key and cells[1].strip() and not cells[1].startswith("//"):
            return key, cells[1].strip()
    return None


def _inline(rest):
    """同一个概念位置只采用一种解析。明确给出的名称优先于单位推断。"""
    rest = rest.strip().rstrip("。；！").strip()
    if not rest or "？" in rest or "?" in rest:
        return None
    if rest.startswith("是指"):
        return "定义", rest[2:]
    clause = re.split(r"，|,(?!\d{3}(?:\D|$))", rest, maxsplit=1)[0].strip()
    clause = clause.removeprefix("的").strip()
    match = _PREDICATE.search(clause)
    if match:
        name = clause[:match.start()].strip()
        value = clause[match.end():].strip()
        if not value:
            return None
        if name and not _key(name):
            return None
        if not name and not (_MEASURE.search(value) or re.fullmatch(_NUMBER, value)):
            return None
        if match[0] in {"不低于", "不高于", "不超过"}:
            value = match[0] + value
        return name or "数值", value

    # 无系词的数量谓词。时间状语不属于属性名。
    clause = re.sub(r"^(?:今年|去年|明年)", "", clause).strip()
    quantity = _MEASURE.search(clause)
    if not quantity:
        return None
    number, unit = quantity.groups()
    key = clause[:quantity.start()].strip()
    if key and not _key(key):
        return None
    if not key:
        key = "年龄" if unit in {"岁", "周岁"} else "数值"
    return key, number + unit


def extract_attributes(corpus, matcher, exts=("md", "txt"), evidence_cap=2):
    """按文档处理文件，避免同时保留整个目录的文本。"""
    docs = ((Path(path).name, read_text(path)) for path in iter_files(corpus, exts))
    return extract_attributes_from_docs(docs, matcher, evidence_cap=evidence_cap)


def extract_attributes_from_docs(docs, matcher, evidence_cap=2):
    """docs 为 (文档名, 文本) 迭代器。返回概念到属性记录列表的映射。"""
    counts = Counter()
    evidence = defaultdict(list)

    def put(concept, key, value, source):
        value = " ".join(value.split()).strip(" ，。；：、\"'“”")
        if not value:
            return
        triple = concept, key, value
        counts[triple] += 1
        samples = evidence[triple]
        if len(samples) < evidence_cap and source not in samples:
            samples.append(source)

    for doc_name, text in docs:
        if not text:
            continue
        lines = text.splitlines()
        coverage = Counter()
        field_mentions = Counter()
        unassigned = []
        for i, raw in enumerate(lines):
            line = raw.strip().replace("**", "").replace("__", "")
            if not line:
                continue
            cells = _cells(line)
            if cells and i + 1 < len(lines):
                following = _cells(lines[i + 1])
                if following and all(_TABLE_SEPARATOR.fullmatch(c) for c in following):
                    continue
            kv = _kv_from_line(line) if cells or not re.search(r"[。；！？].", line) else None
            if kv:
                key, value = kv
                # 有主键值行只解析一次。词典中的完整属性名优先于嵌套前缀。
                spans = matcher.find_spans(key)
                if not cells and spans and spans[0][0] == 0 and spans[0][1] < len(key):
                    _, end, owner = spans[0]
                    label = _key(key[end:].removeprefix("的"))
                    if label:
                        coverage[owner] += 1
                        put(owner, label, value, line)
                        continue
                field_mentions.update({c for _, _, c in matcher.find_spans(value)})
                unassigned.append(kv)
                continue

            mentions = set()
            for sent in split_sentences(line):
                spans = matcher.find_spans(sent)
                mentions.update(c for _, _, c in spans)
                for _, end, concept in spans:
                    rest = sent[end:]
                    attr = _inline(rest)
                    if attr:
                        put(concept, *attr, sent.strip())
            coverage.update(mentions)

        # 仅在文档存在唯一覆盖行数最高的概念时，分配无主键值。
        top = (coverage or field_mentions).most_common(2)
        if top and (len(top) == 1 or top[0][1] > top[1][1]):
            for key, value in unassigned:
                put(top[0][0], key, value, doc_name)

    result = defaultdict(list)
    for (concept, key, value), freq in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        result[concept].append(dict(attr=key, value=value, freq=freq,
                                    evidence=evidence[concept, key, value]))
    return dict(result)
