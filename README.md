# relgraph — 概念关系发现与概念图构建

输入一组概念（如 [newwords](https://github.com/oowpc/newwords) 产出的领域词典）+ 领域语料，
自动发现概念间关系并连成可交互的概念图。**每条边都挂证据句，可回溯到原文**。
纯标准库实现，零第三方依赖。

## 原理

```
概念表
  │
  ① 概念定位: 子串集合扫描, 句子级命中(允许嵌套: 特困人员 ⊂ 特困人员救助供养)
  ② 共现边:   同句共现 + PMI/Dice 打分(单句概念数超限视为清单句, 不计对)
  ③ 类型化边: Hearst 模式
       X 分为 Y、Z     → 分为
       X 包括 Y、Z     → 包括
       A、B 等 H       → 上位(is-a)
       X 是指 Y        → 定义
       X（以下简称 A） → 别名
     触发词主体自动向左扩展为最长概念
  ④ 图构建:   去重聚合 → edges.json + 交互式 graph.html
```

## 用法

```bash
pip install -e .

relgraph --concepts path\to\candidates.txt --corpus path\to\bundles --out out_graph
# 打开 out_graph\graph.html 查看交互式概念图
```

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--concepts` | (必填) | 概念表（newwords 三种产出格式均可） |
| `--corpus` | (必填) | 语料目录或文件 |
| `--out` | `out_graph` | 输出目录 |
| `--min-cooc` | 5 | 共现边最小共现句数 |
| `--min-pmi` | 1.0 | 共现边最小 PMI |
| `--max-sent-concepts` | 20 | 单句概念数上限（防爆组合） |
| `--top-edges` | 400 | 可视化最大边数 |

## 产出

| 文件 | 内容 |
|---|---|
| `edges.json` | 全部类型化边 + 共现边，含证据句 |
| `graph.html` | 交互式概念图：搜索定位、关系类型开关、PMI 滑块、点击边看证据 |

## 路线图

- v0（当前）：共现 + Hearst，本地 HTML 图
- v1：LLM 关系判定（证据句 + 概念对 → 类型/方向/置信度），接 KEOL 配方
- v2：概念别名归并（以下简称 + 嵌入相似）、置信度融合、剪枝、gold 边评测集

## 测试

```bash
python -m unittest discover -s tests
```
