# relgraph — 概念关系发现与概念图构建

输入一组概念（如 [newwords](https://github.com/oowpc/newwords) 产出的领域词典）+ 领域语料，
自动发现概念间关系并连成可交互的概念图。**每条边都挂证据句，可回溯到原文**。
纯标准库实现，零第三方依赖。

> KEOL（genuineknowledge/KEOL）把本仓作为 vendored 依赖收编于 `keol/extract/relgraph/`，
> 本仓为真源，收编版定期同步。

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
  ④ 属性抽取: 概念节点上的键值对(与边互补)
       文档内 K：V / 表格行      → 归属该文档主题概念
       C的A是/为/分为/作为V      → 句内显式属性
       C是指V                   → 定义
       C(的A)为/不低于/不超过 V+单位 → 数值型(元/%/倍/岁/天)
       C(今年)(身高)170厘米 / C16岁  → 数量谓词(属性名可显式, 缺省由单位映射: 岁→年龄)
  ⑤ 图构建:   去重聚合 → edges.json + attributes.json + 交互式 graph.html
```

**适用边界**：属性/关系抽取的前提是"概念已在概念表"——人名地名这类实体靠词表统计发现不灵，需配 NER。
模式路线覆盖显性表述；隐性表述（"小红比小明高两岁"这类关系型属性）需 v1 LLM 开放抽取。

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

## 模式自举：触发词不用提前知道

Hearst 模式的触发词（分为/包括/…）可以从数据里自动挖出来：概念对之间的"空档文本"
按**连接的不同的概念对数**排序，再经嵌套 span 修复和词性过滤（只留动词/介词），
高频候选就是天然的触发词。流程：

```bash
# ① 挖候选触发词
relgraph --concepts candidates.txt --corpus bundles --out out_graph --discover-patterns
# ② 人工审 out_graph\triggers_candidates.txt, 删掉噪声行
# ③ 用审定的触发表重跑: 空档恰等于触发词的概念对 -> 动词关系边(关系名=触发词)
relgraph --concepts candidates.txt --corpus bundles --out out_graph --triggers triggers.txt
```

挖到触发词的同时就得到了关系边——如 `特困人员 —申请→ 救助供养`、`低收入人口 —纳入→ 监测范围`。

## 产出

| 文件 | 内容 |
|---|---|
| `edges.json` | 全部类型化边 + 共现边，含证据句 |
| `attributes.json` | 概念属性键值对（定义/条件/标准/时限…），含频次与出处 |
| `graph.html` | 交互式概念图：搜索定位、关系类型开关、PMI 滑块、点边看证据、**点概念看属性** |

## 路线图

- v0.1：共现 + Hearst，本地 HTML 图
- v0.2：模式自举（触发词自动发现 → 动词关系边）
- v0.3（当前）：概念属性抽取（KV 行 / 定义 / 数值型），点节点看属性
- v1：LLM 关系判定（证据句 + 概念对 → 类型/方向/置信度），接 KEOL 配方
- v2：概念别名归并（以下简称 + 嵌入相似）、置信度融合、剪枝、gold 边评测集

## 测试

```bash
python -m unittest discover -s tests
```
