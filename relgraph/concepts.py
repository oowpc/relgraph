# -*- coding: utf-8 -*-
"""概念表加载(兼容 newwords 的 candidates.txt / ranked_multi.txt / dict.txt)。"""
import os


def load_concepts(path):
    """返回 dict: 概念 -> 频次。只收 len>=2 的概念。"""
    if not os.path.isfile(path):
        raise SystemExit("概念表不存在: " + path)
    concepts = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t") if "\t" in line else line.split()
            if not parts:
                continue
            if parts[0].isdigit() and len(parts) >= 3:    # ranked_multi: 排名,词,频次,...
                w, freq = parts[1], parts[2]
            elif len(parts) >= 6:                          # candidates: 词,频次,PMI,...
                w, freq = parts[0], parts[1]
            elif len(parts) >= 2:                          # dict.txt: 词 频次
                w, freq = parts[0], parts[1]
            else:
                continue
            try:
                freq = int(freq)
            except ValueError:
                continue                                    # 表头等
            if len(w) >= 2:
                concepts[w] = freq
    if not concepts:
        raise SystemExit("概念表为空或格式无法解析: " + path)
    return concepts
