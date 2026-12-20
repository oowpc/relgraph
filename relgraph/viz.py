# -*- coding: utf-8 -*-
"""交互式概念图 HTML 生成(vis-network, 点击边查看证据句)。

输出为无 doctype 的页面片段(本地浏览器直接打开可正常渲染),
同时满足 Artifact 发布的页面契约(单浅色主题、色值全部显式给出)。
"""
import json

TEMPLATE = """<meta charset="utf-8">
<title>__TITLE__</title>
<meta name="claude:viewport-fit-sides" content="cover">
<script src="https://cdn.jsdelivr.net/npm/vis-network@9.1.9/dist/vis-network.min.js"></script>
<style>
/* 布局: 顶栏 + 主区(画布+证据侧栏), 手机宽度上下堆叠; 单一浅色主题为刻意选择 */
:root {
  --bg: #ffffff; --fg: #222222; --muted: #666666; --bd: #dddddd; --ev: #f6f6f6;
}
html, body { height: 100%; }
body { margin: 0; background: var(--bg); color: var(--fg);
       font-family: "Microsoft YaHei", system-ui, sans-serif;
       display: flex; flex-direction: column; }
#bar { padding: 8px max(16px, env(safe-area-inset-right, 0px)) 8px max(16px, env(safe-area-inset-left, 0px));
       border-bottom: 1px solid var(--bd); display: flex; gap: 18px; flex-wrap: wrap;
       align-items: center; font-size: 14px; flex: none; }
#wrap { flex: 1; min-height: 0; display: flex; }
#net { flex: 1; min-width: 0; }
#panel { width: 360px; flex: none; border-left: 1px solid var(--bd);
         padding: 12px max(16px, env(safe-area-inset-right, 0px)) 12px 12px;
         overflow: auto; font-size: 13px; }
#panel h3 { margin: 4px 0 8px; font-size: 15px; line-height: 1.5; }
.ev { background: var(--ev); border-radius: 6px; padding: 8px 10px; margin: 6px 0; line-height: 1.7; }
.tag { padding: 1px 7px; border-radius: 4px; color: #fff; font-size: 12px; }
label { color: var(--muted); }
input[type=checkbox] { margin-right: 2px; }
#q { padding: 2px 6px; }
@media (max-width: 640px) {
  #wrap { flex-direction: column; }
  #net { flex: 1 1 60%; }
  #panel { width: auto; flex: 1 1 40%; border-left: none; border-top: 1px solid var(--bd); }
}
</style>
<div id="bar">
  <b>relgraph 概念图</b>
  <span><label>搜索 </label><input id="q" placeholder="概念名,回车定位"></span>
  <span id="rels"></span>
  <span><label>共现边最小PMI </label><input id="w" type="range" min="0" max="8" step="0.5" value="0"><span id="wv">0</span></span>
  <span id="stat"></span>
</div>
<div id="wrap"><div id="net"></div>
<div id="panel"><h3>证据 / 属性</h3><p class="ev">点击节点看属性, 点击边看证据句(每条边最多 3 条)</p></div>
</div>
<script>
var DATA = __DATA__;
var COLORS = {"共现":"#9e9e9e","分为":"#2e7d32","包括":"#1565c0","上位":"#6a1b9a","定义":"#00838f","别名":"#ef6c00","包含":"#795548"};
var VERB_COLOR = "#546e7a";   /* 触发词抽出的动词关系边统一着色 */
var rels = [];
DATA.edges.forEach(function(e){ if(rels.indexOf(e.relation)<0) rels.push(e.relation); });
var active = new Set(rels);
var relBox = document.getElementById('rels');
rels.forEach(function(r){
  var c = document.createElement('span');
  c.innerHTML = '<label><input type="checkbox" checked data-rel="'+esc(r).replace(/"/g,'&quot;')+'"> <span class="tag" style="background:'+(COLORS[r]||VERB_COLOR)+'">'+esc(r)+'</span></label> ';
  relBox.appendChild(c);
});
relBox.addEventListener('change', function(e){
  var r = e.target.getAttribute('data-rel'); if(!r) return;
  if(e.target.checked){ active.add(r); } else { active.delete(r); }
  render();
});
var minPmi = 0;
document.getElementById('w').addEventListener('input', function(e){
  minPmi = +e.target.value; document.getElementById('wv').textContent = minPmi; render();
});
function esc(s){ return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
var net = null, currentEdges = [];
function render(){
  var edges = DATA.edges.filter(function(e){
    return active.has(e.relation) && (e.relation !== '共现' || (e.pmi||0) >= minPmi);
  });
  currentEdges = edges;
  var ids = new Set();
  edges.forEach(function(e){ ids.add(e.source); ids.add(e.target); });
  var nodes = DATA.nodes.filter(function(n){ return ids.has(n.id); });
  var vNodes = new vis.DataSet(nodes.map(function(n){
    return {id:n.id, label:n.id, value:Math.log2((n.df||1)+1),
            title:n.id + '\\n语料频次 ' + n.freq + ' · 出现句数 ' + n.df};
  }));
  var vEdges = new vis.DataSet(edges.map(function(e,i){
    var typed = e.relation !== '共现';
    return {id:i, from:e.source, to:e.target, value:typed?2:Math.max(0.3, e.pmi||0.3),
            color:{color:COLORS[e.relation]||VERB_COLOR}, dashes:e.relation==='别名',
            arrows: typed ? 'to' : '',
            title: e.relation + (typed?'':' · PMI '+e.pmi) + ' · 证据 ' + e.cooc + ' 句'};
  }));
  document.getElementById('stat').textContent = nodes.length + ' 节点 / ' + edges.length + ' 边';
  var container = document.getElementById('net');
  var data = {nodes:vNodes, edges:vEdges};
  if(net){ net.setData(data); return; }
  net = new vis.Network(container, data, {
    nodes:{shape:'dot', font:{size:16, face:'Microsoft YaHei'}, scaling:{min:10,max:44}},
    edges:{smooth:{type:'continuous'}, scaling:{min:1,max:6}},
    physics:{solver:'forceAtlas2Based', forceAtlas2Based:{springLength:110, gravitationalConstant:-60},
             stabilization:{iterations:200}}
  });
  net.on('click', function(p){
    if(p.edges.length){ showEvidence(currentEdges[p.edges[0]]); }
    else if(p.nodes.length){ showAttrs(p.nodes[0]); }
  });
}
function showAttrs(id){
  var rows = (DATA.attrs||{})[id] || [];
  var h = '<h3>' + esc(id) + '</h3>';
  if(!rows.length){ h += '<p class="ev">未抽取到属性(该概念可能只在关系里出现)</p>'; }
  rows.forEach(function(a){
    h += '<div class="ev"><b>' + esc(a.k) + '</b>：' + esc(a.v) +
         (a.n > 1 ? ' <span style="color:#888">×' + a.n + '</span>' : '') + '</div>';
  });
  document.getElementById('panel').innerHTML = h;
}
function showEvidence(e){
  var p = document.getElementById('panel');
  var h = '<h3>' + esc(e.source) + ' — <span class="tag" style="background:' +
          (COLORS[e.relation]||VERB_COLOR) + '">' + esc(e.relation) + '</span> → ' + esc(e.target) + '</h3>';
  h += '<p>' + (e.relation==='共现' ? ('PMI ' + e.pmi + ' · NPMI ' + e.npmi + ' · Dice ' + e.dice + ' · ') : '') +
       '证据 ' + e.cooc + ' 句</p>';
  if(e.margin != null) h += '<p>监督分类决策分数 ' + e.margin.toFixed(3) + '</p>';
  if(e.probability != null) h += '<p>校准概率 ' + e.probability.toFixed(3) + '</p>';
  if(e.patterns) h += '<p>得分 ' + e.score.toFixed(3) + ' · 第 ' + e.round + ' 轮学习 · ' + esc(e.patterns.join(' / ')) + '</p>';
  (e.evidence||[]).forEach(function(s){ h += '<div class="ev">' + esc(s) + '</div>'; });
  p.innerHTML = h;
}
document.getElementById('q').addEventListener('keydown', function(e){
  if(e.key !== 'Enter' || !net) return;
  var q = e.target.value.trim(); if(!q) return;
  var ids = net.body.data.nodes.getIds({filter:function(n){ return n.label.indexOf(q) >= 0; }});
  if(ids.length){ net.focus(ids[0], {scale:1.3, animation:true}); net.selectNodes(ids); }
});
render();
</script>
"""


def render_html(path, nodes, edges, title="relgraph 概念图", attrs=None):
    data = {"nodes": nodes, "edges": edges, "attrs": attrs or {}}
    js = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", js).replace("__TITLE__", title)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
