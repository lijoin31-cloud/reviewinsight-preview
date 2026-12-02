"use strict";

const pages = {
  overview: "数据总览",
  sentiment: "情感分析",
  attributes: "商品属性",
  statistics: "统计分析",
  recognition: "智能识别",
};
const modelLabels = { tfidf: "TF-IDF + Logistic Regression", roberta: "中文 RoBERTa Base" };
const distributionRule = "一条评论中有正面和负面片段各至少一个，且这两个片段的模型分数均达到 30% 时，正负各计 0.5。其余评论按整评预测类别计 1。";
const numberFormat = new Intl.NumberFormat("zh-CN");
const views = document.querySelector("#view-content");
const main = document.querySelector("#main-content");
const state = {
  view: "overview",
  data: null,
  categoryReference: "",
  inference: {
    model: "tfidf", review: "", file: null, busy: false,
    error: "", results: null, shownModel: null, skipped: 0, page: 0,
  },
};

function safe(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character]);
}

function numeric(value) {
  return value != null && value !== "" && Number.isFinite(Number(value));
}

function count(value) {
  return numeric(value) ? numberFormat.format(Number(value)) : "—";
}

function decimal(value, digits = 3) {
  return numeric(value) ? Number(value).toFixed(digits) : "—";
}

function percent(value, digits = 1) {
  return numeric(value) ? `${decimal(Number(value) * 100, digits)}%` : "—";
}

function width(value) {
  return numeric(value) ? Math.min(Math.max(Number(value) * 100, 0), 100) : 0;
}

function pValue(value) {
  if (!numeric(value)) return "—";
  const p = Number(value);
  if (p === 0) return "< 10⁻³⁰⁰";
  return p < 0.001 ? p.toExponential(2) : p.toFixed(4);
}

function heading(title, description) {
  return `<header class="page-head"><div><h1>${safe(title)}</h1><p>${safe(description)}</p></div></header>`;
}

function card(title, subtitle, content) {
  return `<section class="card"><div class="card-heading"><div><h2>${safe(title)}</h2>${subtitle ? `<p>${safe(subtitle)}</p>` : ""}</div></div>${content}</section>`;
}

function kpi(title, value, detail, icon, tone = "") {
  return `<section class="kpi"><span class="kpi-signal ${tone}" aria-hidden="true"><i class="nav-icon ${icon}"></i></span>
    <div><h2 class="kpi-label">${safe(title)}</h2><p class="kpi-value">${safe(value)}</p><p class="kpi-detail">${safe(detail)}</p></div></section>`;
}

function miniList(items) {
  return `<dl class="mini-list">${items.map(([key, value]) => `<div><dt>${safe(key)}</dt><dd>${safe(value)}</dd></div>`).join("")}</dl>`;
}

function table(caption, columns, rows, className = "") {
  if (!rows.length) return `<p class="slim-note">暂时没有可显示的记录。</p>`;
  return `<div class="table-wrap" tabindex="0" aria-label="${safe(caption)}"><table class="${className}">
    <caption>${safe(caption)}</caption><thead><tr>${columns.map((column) => `<th scope="col">${safe(column)}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(([first, ...rest]) => `<tr><th scope="row">${safe(first)}</th>${rest.map((cell) => `<td>${safe(cell)}</td>`).join("")}</tr>`).join("")}</tbody>
  </table></div>`;
}

function legend(items) {
  return `<div class="legend">${items.map(([label, css]) => `<span class="legend-item"><i class="legend-swatch ${css}" aria-hidden="true"></i>${safe(label)}</span>`).join("")}</div>`;
}

function chartRow(label, segments, end) {
  const description = segments.map(([caption, , , detail]) => `${caption} ${detail}`).join("，");
  return `<div class="chart-label">${safe(label)}</div><div class="chart-track" role="img" aria-label="${safe(description)}" title="${safe(description)}">
    ${segments.map(([, value, css]) => `<span class="${css}" style="width:${width(value)}%"></span>`).join("")}
    </div><div class="chart-total">${safe(end)}</div>`;
}

function categoryTable(categories, caption, weighted = false) {
  const sentimentColumns = weighted ? ["正面折算数", "负面折算数", "正面份额", "负面份额"] : ["正面", "负面", "正面比例", "负面比例"];
  const digits = weighted ? 1 : 2;
  return table(caption, ["商品类别", "评论数", ...sentimentColumns], categories.map((row) => [
    row.category, count(row.total), count(row.positive), count(row.negative), percent(row.positive / row.total, digits), percent(row.negative / row.total, digits),
  ]));
}

function sentimentBalance({ positive, negative, mixed_reviews: mixedReviews }) {
  const positiveRate = positive / (positive + negative);
  return `<div class="flow"><div><div class="distribution-ring" style="--ring-angle:${width(positiveRate)}%" role="img" aria-label="正面份额 ${safe(percent(positiveRate))}">
    <div><strong>${safe(percent(positiveRate))}</strong><small>正面份额</small></div></div>
    ${miniList([["正面折算数", count(positive)], ["负面折算数", count(negative)], ["正负各计 0.5 的评论", count(mixedReviews)]])}</div>
    <p class="slim-note">${distributionRule}</p></div>`;
}

function overview(data) {
  const summary = data.overview;
  const { categories } = summary;
  const maximum = categories.reduce((current, row) => Math.max(current, row.total), 1);
  const sentimentBars = `${legend([["正面折算数", "positive-fill"], ["负面折算数", "negative-fill"]])}<div class="chart-rows">
    ${categories.map((row) => chartRow(row.category, [
      ["正面折算数", row.positive / maximum, "positive-fill", count(row.positive)],
      ["负面折算数", row.negative / maximum, "negative-fill", count(row.negative)],
    ], count(row.total))).join("")}</div>`;

  return `<div class="flow"><section class="hero"><div><h1>本次评论分析</h1><p>查看最近一次成功提交的类别和情感分布。</p>
    <div class="action-row"><a class="primary-button" href="#recognition">分析其他评论</a></div></div>
    <div class="hero-summary"><span>整评情感模型</span><strong>${safe(modelLabels[summary.model] ?? summary.model)}</strong></div></section>
    <div class="kpis">
      ${kpi("有效评论", count(summary.total), `跳过 ${count(summary.skipped)} 条空正文`, "icon-overview")}
      ${kpi("已知商品类别", count(summary.known_category_count), `${count(summary.categorized_reviews)} 条评论归入已知类别`, "icon-attributes", "signal-teal")}
      ${kpi("带人工标签", count(summary.n_labeled), "用于评估模型预测", "icon-sentiment", "signal-amber")}
    </div><div class="grid-main">${card("商品类别情感分布", "类别从正文自动推断，无法推断时记为「未知」。条形显示各类别的正负面折算数。", sentimentBars)}
    ${card("整评情感分布", "按片段分数与整评标签折算", sentimentBalance(data.sentiment))}</div>
    ${card("类别数据明细", "", categoryTable(categories, "按自动推断类别汇总的情感折算结果", true))}</div>`;
}

function confusionMatrix(matrix, model) {
  if (!Array.isArray(matrix) || matrix.length < 2 || matrix.some((row) => !Array.isArray(row) || row.length < 2)) {
    return `<p class="slim-note">暂无混淆矩阵。</p>`;
  }
  return `<div class="table-wrap"><table class="matrix" aria-label="${safe(model)} 混淆矩阵"><caption>行是真实标签，列是预测标签。</caption>
    <thead><tr><th scope="col">真实标签</th><th scope="col">预测负面</th><th scope="col">预测正面</th></tr></thead>
    <tbody><tr><th scope="row">负面</th><td class="matrix-diagonal">${count(matrix[0][0])}</td><td>${count(matrix[0][1])}</td></tr>
    <tr><th scope="row">正面</th><td>${count(matrix[1][0])}</td><td class="matrix-diagonal">${count(matrix[1][1])}</td></tr></tbody></table></div>`;
}

function sentiment(data) {
  const { metrics, comparisons } = data.sentiment;
  const selectedModel = data.overview.model;
  const model = modelLabels[selectedModel] ?? selectedModel;
  const comparisonRows = Object.entries(comparisons ?? {});
  if (!comparisonRows.length && metrics) comparisonRows.push([selectedModel, metrics]);
  const evaluation = metrics ? `<div class="grid-even">${card("模型评价", `使用同一批 ${count(metrics.n_samples)} 条有人工标签的评论，正面为正类。`,
    table("对照人工标签计算的指标", ["模型", "准确率", "精确率", "召回率", "F1"], comparisonRows.map(([key, values]) => [
      `${modelLabels[key] ?? key}${key === selectedModel ? "（当前）" : ""}`,
      percent(values.accuracy, 2), percent(values.precision, 2), percent(values.recall, 2), percent(values.f1, 2),
    ])))}
    ${card("混淆矩阵", "与同批人工标签比较", confusionMatrix(metrics.confusion_matrix, model))}</div>` : card("模型评价", "", `<p class="slim-note">当前没有可用于评价的人工标签。上传带人工标签的 CSV 即可计算准确率、精确率、召回率和 F1。</p>`);
  return `${heading("情感分析", "查看本次评论的正负面折算分布。有人工标签时可核对整评预测表现。")}
    <div class="flow"><div class="grid-even">${card("整评情感分布", `${model} · 按片段分数与整评标签折算`, sentimentBalance(data.sentiment))}
    ${card("按商品类别比较", "各份额以相应类别的评论数为分母。", categoryTable(data.overview.categories, "各自动推断类别的情感折算结果", true))}</div>
    ${evaluation}</div>`;
}

function attributes(data) {
  const { topics, detected_reviews: detectedReviews, total_fragments: totalFragments, unclear_topics: unclearTopics } = data.attributes;
  const fields = [["正面", "positive", "positive-fill"], ["负面", "negative", "negative-fill"], ["情感不确定", "uncertain", "uncertain-fill"]];
  const bars = `${legend(fields.map(([label, , css]) => [label, css]))}<div class="chart-rows">${topics.map((row) => chartRow(row.topic,
    fields.map(([label, key, css]) => [label, row[key] / row.mentions, css, count(row[key])]), count(row.mentions))).join("")}</div>`;
  const details = table("识别到主题的片段", ["主题", "涉及评论", "片段数", "正面", "负面", "情感不确定"], topics.map((row) => [
    row.topic, count(row.review_count), count(row.mentions), count(row.positive), count(row.negative), count(row.uncertain),
  ]));
  const examples = topics.filter((row) => row.examples.length).map((row) => `<details class="example-group"><summary>${safe(row.topic)}</summary>
    <ul class="example-list">${row.examples.map((example) => `<li>${pill(example.sentiment)}<blockquote>${safe(example.evidence_text)}</blockquote></li>`).join("")}</ul></details>`).join("");
  return `${heading("商品属性", "根据本次评论的原文片段，汇总识别到的主题和相应情感。")}
    <div class="flow"><div class="kpis">
      ${kpi("全部片段", count(totalFragments), `${count(data.overview.total)} 条评论`, "icon-overview")}
      ${kpi("识别到主题的评论", count(detectedReviews), "至少一个片段有明确主题", "icon-attributes", "signal-teal")}
      ${kpi("主题不确定的片段", count(unclearTopics), "单独计入主题识别覆盖情况", "icon-statistics", "signal-amber")}
    </div>${topics.length ? `${card("按主题划分的片段情感", "条形长度表示该主题的情感构成，右侧显示片段数。", bars)}
    ${card("主题明细", "一条评论的多个片段可以涉及同一主题。", details)}
    ${examples ? card("原文证据", "展开主题查看当前批次的评论片段。", `<div class="example-groups">${examples}</div>`) : ""}` : card("片段主题", "", `<p class="slim-note">本次评论中暂无可确定的片段主题。原文及片段情感仍可在智能识别页查看。</p>`)}</div>`;
}

function oddsTable(rows, caption) {
  return table(caption, ["变量", "回归系数", "标准误", "z", "OR", "95% 置信区间", "p 值"], rows.map((row) => [
    row.term, decimal(row.coefficient), decimal(row.std_error), decimal(row.z_statistic), decimal(row.odds_ratio),
    `${decimal(row.or_ci_lower)} 至 ${decimal(row.or_ci_upper)}`, pValue(row.p_value),
  ]));
}

function regressionDetail(model, caption) {
  return `<div class="flow">${table("似然比整体检验", ["有效样本量", "LR χ²", "自由度", "p 值", "McFadden R²"], [[
    count(model.n_obs), decimal(model.lr_statistic), count(model.lr_df), pValue(model.lr_p_value), decimal(model.mcfadden_r2, 4),
  ]])}${oddsTable(model.terms, caption)}</div>`;
}

function categoryRegressionResults(stat) {
  const reference = state.categoryReference;
  if (!reference || !Object.hasOwn(stat.category_regressions, reference)) {
    return "";
  }
  return regressionDetail(stat.category_regressions[reference], `相对于「${reference}」的正面优势比`);
}

function statistics(data) {
  const stat = data.statistics;
  const sourceDescription = stat.source === "人工标签"
    ? "当前批次的人工标签完整，统计统一使用人工标签。"
    : "当前批次缺少完整人工标签，统计统一使用整评模型的预测结果。类别和情感都根据同一条正文推断时，结果反映两种预测之间的关联。";
  const scope = miniList([["统计情感来源", stat.source], ["当前批次评论", count(stat.n_obs)], ["参与类别分析的评论", count(stat.n_obs - stat.excluded_unknown_categories)], ["类别未知，排除于类别分析", count(stat.excluded_unknown_categories)]]);
  const chiSquare = stat.chi_square;
  const tests = chiSquare ? table("当前批次的 Pearson χ² 独立性检验", ["样本量", "χ²", "自由度", "p 值", "Cramér’s V", "最小期望频数"], [[
    count(chiSquare.n_obs), decimal(chiSquare.statistic), count(chiSquare.df), pValue(chiSquare.p_value), decimal(chiSquare.cramers_v, 4), decimal(chiSquare.expected_min),
  ]]) : `<p class="slim-note">${safe(stat.chi_square_message)}</p>`;
  const references = Object.keys(stat.category_regressions);
  const categoryNote = stat.category_message ? `<p class="slim-note">${safe(stat.category_message)}</p>` : "";
  const categoryFit = references.length ? `<div class="flow"><label class="field-label" for="category-reference">参考类别</label>
    <span class="select-field"><select id="category-reference"><option value="">请选择参考类别</option>${references.map((reference) => `<option value="${safe(reference)}" ${reference === state.categoryReference ? "selected" : ""}>${safe(reference)}</option>`).join("")}</select></span>
    ${categoryNote}
    <div id="category-regression-results" aria-live="polite">${categoryRegressionResults(stat)}</div></div>` : `<p class="slim-note">${safe(stat.category_message)}</p>`;
  const attributeNote = stat.attribute_message ? `<p class="slim-note">${safe(stat.attribute_message)}</p>` : "";
  const attributeFit = stat.attribute_regression ? `<div class="flow">${attributeNote}${regressionDetail(stat.attribute_regression, "各主题与整条评论正面情感的关联")}</div>` : attributeNote;

  return `${heading("统计分析", "查看当前批次的类别关联与 Logistic 回归。结果可用于探索，因果判断需要额外证据。")}
    <div class="flow">${card("统计口径", sourceDescription, scope)}
    ${card("商品类别与情感的独立性检验", "商品类别来自正文推断。Pearson χ² 检验独立性，Cramér’s V 衡量关联强度。", `<div class="flow">${categoryTable(stat.categories, "类别与统计情感标签的列联表")}${tests}</div>`)}
    ${card("商品类别 Logistic 回归", "OR 表示类别相对于所选参考类别的正面情感优势之比。", categoryFit)}
    ${card("片段主题 Logistic 回归", "自变量为评论中是否识别到相应主题。OR 比较控制其他入模主题后的正面情感优势。", attributeFit)}</div>`;
}

function pill(text) {
  const tone = { 正面: "is-positive", 负面: "is-negative", 混合: "is-mixed", 不确定: "is-neutral" }[text] ?? "";
  return `<span class="pill ${tone}">${safe(text)}</span>`;
}

function fragmentResults(fragments) {
  if (!fragments.length) return `<p class="slim-note">没有可分析的评论片段。</p>`;
  return `<ol class="fragment-results">${fragments.map((fragment) => `<li>
    <div class="action-row"><strong>主题 ${safe(fragment.topic)}</strong>${pill(fragment.sentiment)}
    ${fragment.sentiment_source === "规则" ? '<small class="field-help">规则判断</small>' :
      numeric(fragment.confidence) ? `<small class="field-help">RoBERTa 分数 ${percent(fragment.confidence, 2)}</small>` : ""}</div>
    <blockquote>${safe(fragment.evidence_text)}</blockquote>
    </li>`).join("")}</ol>`;
}

function reviewResult(result, open) {
  const splitDistribution = result.distribution?.positive === 0.5 && result.distribution.negative === 0.5;
  return `<details class="review-result" ${open ? "open" : ""}><summary><strong class="result-preview">${safe(result.review)}</strong>${pill(result.sentiment || "—")}</summary>
    <div class="result-body"><p>${safe(result.review)}</p>
    <div class="result-meta"><span>推断类别 <strong>${safe(result.category)}</strong></span>${result.label ? `<span>人工标签 <strong>${safe(result.label)}</strong></span>` : ""}</div>
    <div class="result-section"><h3>整条评论情感</h3><div class="action-row">${pill(result.sentiment || "—")}
    <span class="field-help">预测分数 ${percent(result.confidence, 2)} · 正类分数 ${percent(result.positive_probability, 2)}</span></div>
    ${splitDistribution ? `<p class="field-help">计入分布时，正面与负面各计 0.5。</p>` : ""}</div>
    <div class="result-section"><h3>片段主题与情感</h3>${fragmentResults(result.fragments ?? [])}</div>
    </div></details>`;
}

const pageSize = 8;

function resultsPanel(input) {
  if (input.results === null) return "";
  if (!input.results.length) return card("识别结果", "", `<p class="slim-note">没有可分析的评论。</p>`);
  const first = input.page * pageSize;
  const entries = input.results.slice(first, first + pageSize);
  const totalPages = Math.ceil(input.results.length / pageSize);
  const pagination = totalPages > 1 ? `<div class="pager">
    <button class="secondary-button compact" type="button" data-action="previous" ${input.page === 0 ? "disabled" : ""}>上一页</button>
    <span>第 ${input.page + 1} / ${totalPages} 页</span>
    <button class="secondary-button compact" type="button" data-action="next" ${input.page + 1 >= totalPages ? "disabled" : ""}>下一页</button></div>` : "";
  const skipped = input.skipped ? `，跳过 ${count(input.skipped)} 条空正文` : "";
  return `<section id="result-panel" class="card" tabindex="-1"><div class="card-heading"><div><h2>识别结果</h2>
    <p>${safe(modelLabels[input.shownModel])} · ${count(input.results.length)} 条${skipped}</p></div>
    <div class="action-row"><a class="secondary-button compact" href="#overview">查看本次数据总览</a><button class="secondary-button compact" type="button" data-action="export">导出 CSV</button></div></div>
    <div class="flow"><p class="slim-note">情感分数是未经校准的模型输出。</p>
    ${entries.map((item) => reviewResult(item, input.results.length === 1)).join("")}${pagination}</div></section>`;
}

function recognition() {
  const input = state.inference;
  const disabled = input.busy ? "disabled" : "";
  const options = Object.entries(modelLabels).map(([key, label]) => `<option value="${key}" ${key === input.model ? "selected" : ""}>${safe(label)}</option>`).join("");
  return `${heading("智能识别", "输入单条评论或上传 CSV 文件。分析完成后，四个分析页面同步使用本次结果。")}
    <div class="flow"><section class="card"><div class="card-heading"><div><h2>分析设置</h2><p>以下设置同时适用于单条评论和批量识别。</p></div></div>
    <div class="form-grid"><label for="review-model">整评情感模型</label><span class="select-field"><select id="review-model" ${disabled}>${options}</select></span>
    <p class="field-help">片段情感自动使用 RoBERTa。</p></div></section>
    <div class="grid-even">
    ${card("单条评论", "", `<form class="form-grid" data-form="single"><label for="review-text">评论正文<textarea id="review-text" name="review" placeholder="例如：包装很仔细，但是送货有点慢。" required ${disabled}>${safe(input.review)}</textarea></label><div class="action-row"><button class="primary-button" type="submit" ${disabled}>分析评论</button></div></form>`)}
    ${card("批量分析", "", `<form class="form-grid" data-form="csv"><div class="file-field"><label for="review-file">CSV 文件</label><input type="file" id="review-file" name="file" accept=".csv,text/csv" aria-describedby="file-instructions label-instructions selected-file" ${disabled}>
    <p class="field-help" id="file-instructions">正文列可命名为 review、评论、评论内容、内容或 text。支持 UTF-8 和 GB18030，文件不超过 64 MiB。</p>
    <p class="field-help" id="label-instructions">可选人工标签列为 label、sentiment_label、人工标签、情感标签或标签。0 或「负面」表示负面，1 或「正面」表示正面，未标注可留空。</p><p class="field-help" id="selected-file">${input.file ? `已选择 ${safe(input.file.name)}` : ""}</p></div>
    <div class="action-row"><button class="primary-button" type="submit" ${disabled}>上传并分析</button></div></form>`)}
    </div>
    ${input.busy ? `<p class="notice" role="status"><span class="spinner" aria-hidden="true"></span>正在本地分析评论和片段情感。首次运行需要加载模型。</p>` : ""}
    ${input.error ? `<p class="notice error" role="alert" tabindex="-1" id="inference-error">${safe(input.error)}</p>` : ""}
    ${resultsPanel(input)}</div>`;
}

const renderPage = { overview, sentiment, attributes, statistics, recognition };

function render() {
  if (state.view === "recognition" || state.data) {
    views.innerHTML = renderPage[state.view](state.data);
  } else {
    const description = state.inference.busy ? "正在分析已提交的评论，完成后将在此显示结果。" : "提交单条评论或 CSV 文件后，本页会显示本次分析结果。";
    views.innerHTML = `${heading(pages[state.view], "基于当前提交的评论数据")}
      <section class="initial-state flow"><p role="status">${description}</p>
      <div class="action-row"><a class="primary-button" href="#recognition">前往智能识别</a></div></section>`;
  }
}

function locationChanged(moveFocus) {
  const hash = window.location.hash.slice(1);
  if (hash === "main-content") return;
  state.view = Object.hasOwn(pages, hash) ? hash : "overview";
  document.querySelector("#current-page").textContent = pages[state.view];
  document.title = `${pages[state.view]} · ReviewInsight`;
  document.querySelectorAll("[data-nav]").forEach((link) => {
    if (link.dataset.nav === state.view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  render();
  if (moveFocus) {
    window.scrollTo(0, 0);
    main.focus({ preventScroll: true });
  }
}

function connectionState(label, failed = false) {
  const badge = document.querySelector("#connection-state");
  badge.classList.toggle("is-offline", failed);
  badge.innerHTML = `<span class="connection-dot" aria-hidden="true"></span>${safe(label)}`;
}

async function requestJson(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("无法连接本地服务，请确认 ReviewInsight 已启动。");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok || body === null) {
    throw new Error(body?.error?.message || body?.error || body?.message || body?.detail || `本地请求失败（HTTP ${response.status}）。`);
  }
  return body;
}

async function checkConnection() {
  try {
    await requestJson("/healthz");
    connectionState("本地服务已连接");
  } catch {
    connectionState("连接失败", true);
  }
}

async function analyze(form) {
  const input = state.inference;
  const useCsv = form.dataset.form === "csv";
  if (input.busy) return;
  const review = input.review.trim();
  if ((useCsv && !input.file) || (!useCsv && !review)) {
    input.error = useCsv ? "请选择需要分析的 CSV 文件。" : "请输入评论正文。";
    render();
    document.querySelector("#inference-error")?.focus();
    return;
  }

  const model = input.model;
  const params = new URLSearchParams({ model });
  input.busy = true;
  input.error = "";
  render();
  let target = "#result-panel";
  try {
    const data = useCsv ? await requestJson(`/api/reviews/csv?${params}`, {
      method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: input.file,
    }) : await requestJson("/api/reviews", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reviews: [review], model }),
    });
    state.data = data.analysis;
    state.categoryReference = "";
    input.results = data.results;
    input.skipped = data.skipped_rows ?? 0;
    input.page = 0;
    input.shownModel = model;
    connectionState("本地服务已连接");
  } catch (error) {
    input.error = error.message;
    target = "#inference-error";
  } finally {
    input.busy = false;
    render();
    if (state.view === "recognition") {
      document.querySelector(target)?.focus();
    }
  }
}

function csvCell(value) {
  const text = String(value ?? "");
  // 导出的正文可能含公式前缀，按文本写入电子表格。
  const literal = typeof value === "string" && /^[\s]*[=+@-]/.test(text) ? `'${text}` : text;
  return `"${literal.replace(/"/g, '""')}"`;
}

function exportResults() {
  const input = state.inference;
  const header = ["review", "model", "category", "label", "sentiment", "confidence", "positive_score", "fragments"];
  const rows = input.results.map((item) => [
    item.review, input.shownModel, item.category, item.label, item.sentiment, item.confidence, item.positive_probability,
    JSON.stringify(item.fragments ?? []),
  ]);
  const csv = [header, ...rows].map((row) => row.map(csvCell).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "reviewinsight-results.csv";
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

views.addEventListener("input", (event) => {
  if (event.target.id === "review-text") state.inference.review = event.target.value;
});

views.addEventListener("change", (event) => {
  const input = state.inference;
  const field = event.target;
  if (field.id === "review-model") input.model = field.value;
  if (field.id === "category-reference") {
    state.categoryReference = field.value;
    document.querySelector("#category-regression-results").innerHTML = categoryRegressionResults(state.data.statistics);
  }
  if (field.id === "review-file") {
    input.file = field.files[0] ?? null;
    document.querySelector("#selected-file").textContent = input.file ? `已选择 ${input.file.name}` : "";
  }
});

views.addEventListener("submit", (event) => {
  if (!event.target.dataset.form) return;
  event.preventDefault();
  analyze(event.target);
});

views.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-action]");
  if (!button) return;
  const action = button.dataset.action;
  if (action === "export") {
    exportResults();
  } else if (action === "previous" || action === "next") {
    state.inference.page += action === "next" ? 1 : -1;
    render();
    document.querySelector("#result-panel").focus();
  }
});

window.addEventListener("hashchange", () => locationChanged(true));
locationChanged(false);
checkConnection();
