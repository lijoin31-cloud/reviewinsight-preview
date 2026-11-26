"use strict";

const pages = {
  overview: "数据总览",
  sentiment: "情感分析",
  attributes: "商品属性",
  statistics: "统计分析",
  recognition: "智能识别",
};

const samples = [
  {
    category: "文具", sentiment: "正面", split: true,
    text: "活页本的纸面写起来很顺滑，不过封面颜色偏暗。",
    fragments: [["纸面", "正面", "纸面写起来很顺滑"], ["封面颜色", "负面", "封面颜色偏暗"]],
  },
  {
    category: "文具", sentiment: "正面",
    text: "水笔出墨均匀，记笔记很舒服。",
    fragments: [["出墨", "正面", "出墨均匀"]],
  },
  {
    category: "家居用品", sentiment: "负面",
    text: "桌垫的边角一直翘着，放杯子不稳。",
    fragments: [["边角", "负面", "边角一直翘着"]],
  },
  {
    category: "家居用品", sentiment: "正面",
    text: "收纳盒卡扣牢固，叠放也不晃。",
    fragments: [["卡扣", "正面", "卡扣牢固"]],
  },
  {
    category: "数码配件", sentiment: "负面", split: true,
    text: "支架底座很稳，只是转轴调起来有点费力。",
    fragments: [["底座", "正面", "底座很稳"], ["转轴", "负面", "转轴调起来有点费力"]],
  },
];

const colors = { 正面: "positive-fill", 负面: "negative-fill" };
const percent = (value) => `${(value * 100).toFixed(1)}%`;
const content = document.querySelector("#view-content");
const main = document.querySelector("#main-content");

function contributions(sample) {
  if (sample.split) return [0.5, 0.5];
  return sample.sentiment === "正面" ? [1, 0] : [0, 1];
}

function categoryCounts(weighted) {
  const counts = new Map();
  for (const sample of samples) {
    const countsForCategory = counts.get(sample.category) ?? { total: 0, positive: 0, negative: 0 };
    const [positive, negative] = weighted ? contributions(sample) : [Number(sample.sentiment === "正面"), Number(sample.sentiment === "负面")];
    countsForCategory.total += 1;
    countsForCategory.positive += positive;
    countsForCategory.negative += negative;
    counts.set(sample.category, countsForCategory);
  }
  return counts;
}

const weightedCategories = categoryCounts(true);
const statsCategories = categoryCounts(false);

function heading(title, description) {
  return `<header class="page-head"><div><h1>${title}</h1><p>${description}</p></div></header>`;
}

function card(title, description, body) {
  return `<section class="card"><div class="card-heading"><div><h2>${title}</h2>${description ? `<p>${description}</p>` : ""}</div></div>${body}</section>`;
}

function kpi(label, value, detail, icon, tone = "") {
  return `<section class="kpi"><span class="kpi-signal ${tone}" aria-hidden="true"><i class="nav-icon ${icon}"></i></span>
    <div><h2 class="kpi-label">${label}</h2><p class="kpi-value">${value}</p><p class="kpi-detail">${detail}</p></div></section>`;
}

function miniList(items) {
  return `<dl class="mini-list">${items.map(([label, value]) => `<div><dt>${label}</dt><dd>${value}</dd></div>`).join("")}</dl>`;
}

function table(caption, headings, rows) {
  return `<div class="table-wrap" tabindex="0" aria-label="${caption}"><table>
    <caption>${caption}</caption><thead><tr>${headings.map((label) => `<th scope="col">${label}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(([label, ...cells]) => `<tr><th scope="row">${label}</th>${cells.map((cell) => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody>
    </table></div>`;
}

function categoryChart() {
  const max = Math.max(...Array.from(weightedCategories.values(), (row) => row.total));
  const rows = Array.from(weightedCategories, ([category, row]) => `<div class="chart-label">${category}</div>
    <div class="chart-track" role="img" aria-label="正面折算数 ${row.positive}，负面折算数 ${row.negative}">
      <span class="positive-fill" style="width:${percent(row.positive / max)}"></span>
      <span class="negative-fill" style="width:${percent(row.negative / max)}"></span>
    </div><div class="chart-total">${row.total}</div>`);
  return `<div class="legend">${Object.entries(colors).map(([label, css]) => `<span class="legend-item"><i class="legend-swatch ${css}" aria-hidden="true"></i>${label}</span>`).join("")}</div>
    <div class="chart-rows">${rows.join("")}</div>`;
}

function sentimentChart() {
  const positive = Array.from(weightedCategories.values()).reduce((sum, row) => sum + row.positive, 0);
  const negative = samples.length - positive;
  const positiveShare = percent(positive / samples.length);
  const split = samples.filter((sample) => sample.split).length;
  return `<div class="distribution-ring" style="--ring-angle:${positiveShare}" role="img" aria-label="示例正面份额 ${positiveShare}"><div><strong>${positiveShare}</strong><small>正面份额</small></div></div>
    ${miniList([["正面折算数", positive], ["负面折算数", negative], ["正负各占一半的评论", split]])}`;
}

function overview() {
  return `<div class="flow"><section class="hero"><div><h1>中文评论分析工作台</h1><p>浏览虚构评论的情感分布、商品属性与识别详情。</p>
    <div class="action-row"><a class="primary-button" href="#recognition">查看识别示例</a></div></div>
    <div class="hero-summary"><span>演示范围</span><strong>${samples.length} 条虚构评论</strong></div></section>
    <div class="kpis">
      ${kpi("示例评论", samples.length, "展示整评与片段情感", "icon-overview")}
      ${kpi("商品类别", weightedCategories.size, "按类别查看示例情感", "icon-attributes", "signal-teal")}
      ${kpi("混合情感", samples.filter((sample) => sample.split).length, "正负各计 0.5", "icon-sentiment", "signal-amber")}
    </div><div class="grid-main">
    ${card("商品类别情感分布", "条形显示示例评论的正负面折算数。", categoryChart())}
    ${card("整评情感分布", "按示例整评与片段情感折算。", sentimentChart())}</div></div>`;
}

function sentiment() {
  const categoryRows = Array.from(weightedCategories, ([category, row]) => [
    category, row.total, row.positive, row.negative, percent(row.positive / row.total),
  ]);
  return `${heading("情感分析", "查看虚构评论的正负面分布和类别明细。")}
    <div class="grid-even">
      ${card("整评情感分布", "", sentimentChart())}
      ${card("按商品类别比较", "各份额以相应类别的示例评论数为分母。", table(
        "示例类别情感明细", ["商品类别", "评论数", "正面折算数", "负面折算数", "正面份额"], categoryRows,
      ))}</div>`;
}

function pill(value) {
  const style = value === "正面" ? "is-positive" : "is-negative";
  return `<span class="pill ${style}">${value}</span>`;
}

function attributes() {
  const fragments = samples.flatMap((sample) => sample.fragments);
  const evidence = fragments.map(([topic, value, quote]) => `<details class="example-group"><summary>${topic}</summary>
    <ul class="example-list"><li>${pill(value)}<blockquote>${quote}</blockquote></li></ul></details>`);
  return `${heading("商品属性", "展开任一属性，查看对应的示例片段和情感。")}
    ${card("片段主题与原文证据", "", `<div class="example-groups">${evidence.join("")}</div>`)}`;
}

function statistics() {
  const rows = Array.from(statsCategories, ([category, row]) => [category, row.positive, row.negative, row.total]);
  return `${heading("统计分析", "查看虚构评论的类别与标签列联表。")}
    ${card("商品类别与情感标签", "列联表对每条示例评论保留一个整评标签。", table(
      "示例列联表", ["商品类别", "正面", "负面", "评论数"], rows,
    ))}
    <p class="static-note slim-note">统计检验需要运行 Python 后端并提交评论。</p>`;
}

function sampleDetail(index) {
  const sample = samples[index];
  const fragments = sample.fragments.map(([topic, value, quote]) => `<li><div class="action-row"><strong>${topic}</strong>${pill(value)}</div><blockquote>${quote}</blockquote></li>`);
  return `<div class="flow">
    <blockquote class="sample-quote">${sample.text}</blockquote>
    <div class="result-meta"><span>示例类别 <strong>${sample.category}</strong></span><span>示例整评情感 ${pill(sample.sentiment)}</span></div>
    ${sample.split ? '<p class="slim-note">此示例的正面与负面各计 0.5。</p>' : ""}
    <div class="result-section"><h3>片段主题与情感</h3><ul class="fragment-results">${fragments.join("")}</ul></div>
    </div>`;
}

function recognition() {
  const choices = samples.map((sample, index) => `<option value="${index}">${sample.category} · ${sample.text}</option>`);
  return `${heading("智能识别", "选择虚构评论，查看整评标签和片段情感示例。")}
    <div class="flow">
    ${card("识别示例", "单条识别和 CSV 批量分析需要运行 Python 后端。", `<div class="form-grid">
      <label for="sample-select">示例评论</label><span class="select-field sample-field"><select id="sample-select">${choices.join("")}</select></span>
      <div id="sample-result" aria-live="polite">${sampleDetail(0)}</div></div>`)}
    </div>`;
}

const views = { overview, sentiment, attributes, statistics, recognition };

function render(moveFocus = false) {
  const route = window.location.hash.slice(1);
  if (moveFocus && route === "main-content") return;
  const current = Object.hasOwn(pages, route) ? route : "overview";
  document.title = `${pages[current]} · ReviewInsight 静态预览`;
  document.querySelector("#current-page").textContent = pages[current];
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === current) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  content.innerHTML = views[current]();
  if (moveFocus) main.focus();
}

content.addEventListener("change", (event) => {
  if (event.target.id !== "sample-select") return;
  const index = Number(event.target.value);
  if (Number.isInteger(index) && samples[index]) {
    document.querySelector("#sample-result").innerHTML = sampleDetail(index);
  }
});

window.addEventListener("hashchange", () => render(true));
render();

