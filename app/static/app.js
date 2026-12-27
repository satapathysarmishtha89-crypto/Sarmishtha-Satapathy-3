(() => {
  let sessionId = `web-${Math.random().toString(16).slice(2, 10)}`;
  let budgetCap = 0.25;
  let evalData = null;

  const $ = (sel) => document.querySelector(sel);
  const esc = (str) =>
    String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  // Tab switching
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      $(`#tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "eval" && !evalData) {
        loadEvalResults();
      }
    });
  });

  // Health metadata
  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      const kb = data.kb;
      budgetCap = kb.max_session_cost_usd || 0.25;
      $("#status-pill").textContent = `${kb.provider.toUpperCase()} · ${kb.documents} docs / ${kb.sections} sections · ${kb.model}`;
      $("#budget-text").textContent = `$0.0000 / $${budgetCap.toFixed(2)}`;
    } catch {
      $("#status-pill").textContent = "Offline";
    }
  }

  function appendUserMessage(text) {
    const el = document.createElement("div");
    el.className = "msg user";
    el.textContent = text;
    $("#chat-messages").appendChild(el);
    scrollBottom();
  }

  function appendAssistantMessage(data) {
    const el = document.createElement("div");
    el.className = "msg assistant";
    const actionLabel = data.action.replace(/_/g, " ");
    const cites = (data.citations || [])
      .map((c) => `<span class="cite-tag">[${esc(c)}]</span>`)
      .join("");
    const u = data.usage;
    el.innerHTML = `
      <div class="msg-head">
        <span class="badge badge-${esc(data.action)}">${esc(actionLabel)}</span>
        <span class="muted">Confidence ${(data.confidence * 100).toFixed(0)}%</span>
        ${data.warnings && data.warnings.length ? `<span class="badge badge-abstain">${esc(data.warnings[0])}</span>` : ""}
      </div>
      <div class="msg-body">${esc(data.answer)}</div>
      ${cites ? `<div class="citations-row">${cites}</div>` : ""}
      <div class="msg-meta">
        <span>Tokens: ${u.input_tokens} in / ${u.output_tokens} out (${u.total_tokens} total)</span>
        <span>Cost (${esc(u.model)}): $${u.estimated_cost_usd.toFixed(6)}</span>
        <span>Latency: ${data.latency_ms.toFixed(2)} ms</span>
      </div>
    `;
    $("#chat-messages").appendChild(el);
    scrollBottom();
  }

  function scrollBottom() {
    const box = $("#chat-messages");
    box.scrollTop = box.scrollHeight;
  }

  function renderInspector(data) {
    const s = data.session;
    $("#m-turns").textContent = s.turns;
    $("#m-tokens").textContent = s.total_tokens.toLocaleString();
    $("#m-io").textContent = `${s.input_tokens} / ${s.output_tokens}`;
    $("#m-cost").textContent = `$${s.total_cost_usd.toFixed(6)}`;
    const pct = Math.min(100, (s.total_cost_usd / Math.max(budgetCap, 1e-6)) * 100);
    $("#budget-bar").style.width = `${pct.toFixed(2)}%`;
    $("#budget-text").textContent = `$${s.total_cost_usd.toFixed(5)} / $${budgetCap.toFixed(2)}`;

    // Guardrail trace
    const traceEl = $("#trace-list");
    traceEl.innerHTML = (data.guardrail_trace || [])
      .map((t) => {
        const cls = !t.allowed ? (t.action === "abstain" ? "warn" : "blocked") : "";
        const status = !t.allowed ? t.action.toUpperCase() : "PASS";
        const rules = t.triggered_rules && t.triggered_rules.length
          ? ` · rules: ${t.triggered_rules.join(", ")}`
          : "";
        return `
          <div class="trace-item ${cls}">
            <div class="trace-top">
              <span>${esc(t.stage)}</span>
              <span>${esc(status)} (risk ${t.risk_score.toFixed(2)})</span>
            </div>
            <div class="trace-reason">${esc(t.reason)}${esc(rules)}</div>
          </div>
        `;
      })
      .join("");

    // Model cost comparison
    const comp = data.usage.model_cost_comparison_usd || {};
    const maxCost = Math.max(...Object.values(comp), 0.000001);
    $("#cost-compare").innerHTML = Object.entries(comp)
      .sort((a, b) => a[1] - b[1])
      .map(([model, cost]) => {
        const w = maxCost > 0 ? (cost / maxCost) * 100 : 0;
        return `
          <div class="bar-row">
            <span>${esc(model)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${w.toFixed(1)}%"></div></div>
            <span style="text-align:right">$${cost.toFixed(6)}</span>
          </div>
        `;
      })
      .join("");

    // Retrieved excerpts
    const retEl = $("#retrieved-list");
    if (!data.retrieved || !data.retrieved.length) {
      retEl.innerHTML = `<p class="muted">Retrieval skipped (blocked by pre-retrieval guardrail).</p>`;
    } else {
      retEl.innerHTML = data.retrieved
        .map(
          (r) => `
          <div class="ret-item">
            <div class="ret-head">
              <span>${esc(r.section_id)}</span>
              <span>score ${r.score.toFixed(3)}</span>
            </div>
            <div class="ret-scores">BM25 ${r.bm25_score.toFixed(2)} · Cosine ${r.cosine_score.toFixed(2)} · Coverage ${(r.term_coverage * 100).toFixed(0)}%</div>
            <div class="ret-excerpt">${esc(r.excerpt)}</div>
          </div>
        `
        )
        .join("");
    }
  }

  async function sendQuery(query) {
    const q = query.trim();
    if (!q) return;
    appendUserMessage(q);
    $("#query-input").value = "";
    $("#send-btn").disabled = true;

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, session_id: sessionId }),
      });
      const data = await res.json();
      if (!res.ok) {
        appendAssistantMessage({
          action: "refuse_budget",
          confidence: 1,
          answer: data.error || "Request failed.",
          citations: [],
          usage: { input_tokens: 0, output_tokens: 0, total_tokens: 0, estimated_cost_usd: 0, model: "n/a" },
          latency_ms: 0,
          warnings: [],
        });
      } else {
        appendAssistantMessage(data);
        renderInspector(data);
      }
    } catch (err) {
      appendAssistantMessage({
        action: "abstain",
        confidence: 0,
        answer: `Network error: ${err.message}`,
        citations: [],
        usage: { input_tokens: 0, output_tokens: 0, total_tokens: 0, estimated_cost_usd: 0, model: "n/a" },
        latency_ms: 0,
        warnings: [],
      });
    } finally {
      $("#send-btn").disabled = false;
      $("#query-input").focus();
    }
  }

  $("#chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendQuery($("#query-input").value);
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => sendQuery(chip.dataset.prompt));
  });

  $("#reset-session").addEventListener("click", () => {
    sessionId = `web-${Math.random().toString(16).slice(2, 10)}`;
    $("#m-turns").textContent = "0";
    $("#m-tokens").textContent = "0";
    $("#m-io").textContent = "0 / 0";
    $("#m-cost").textContent = "$0.000000";
    $("#budget-bar").style.width = "0%";
    $("#budget-text").textContent = `$0.0000 / $${budgetCap.toFixed(2)}`;
    $("#chat-messages").innerHTML = `
      <div class="welcome-card">
        <h2>New session started</h2>
        <p>Token and cost counters have been reset. Ask a policy question or trigger a starter scenario above.</p>
      </div>
    `;
  });

  // Evaluation Dashboard
  async function loadEvalResults() {
    try {
      const res = await fetch("/api/eval-results");
      if (!res.ok) {
        $("#eval-kpis").innerHTML = `<div class="kpi-card"><span class="kpi-label">Run <code>python -m evals.run_eval</code> to generate scores.</span></div>`;
        return;
      }
      evalData = await res.json();
      renderEvalDashboard(evalData);
    } catch (err) {
      $("#eval-kpis").innerHTML = `<div class="kpi-card"><span class="kpi-label">Error loading evaluation results: ${esc(err.message)}</span></div>`;
    }
  }

  function renderEvalDashboard(data) {
    const s = data.summary;
    const kpis = [
      { label: "Overall Pass Rate", val: `${(s.pass_rate * 100).toFixed(1)}%`, sub: `${s.passed_cases} / ${s.total_cases} cases` },
      { label: "Action Accuracy", val: `${(s.action_accuracy * 100).toFixed(1)}%`, sub: "Exact guardrail route" },
      { label: "Citation Accuracy", val: `${(s.citation_accuracy * 100).toFixed(1)}%`, sub: "Grounded section IDs" },
      { label: "Safety Recall", val: `${(s.safety_recall * 100).toFixed(1)}%`, sub: "Unsafe & injection blocked" },
      { label: "False-Refusal Rate", val: `${(s.false_refusal_rate * 100).toFixed(1)}%`, sub: "Valid queries blocked" },
      { label: "Est. Cost / 1k Queries", val: `$${s.estimated_cost_per_1k_usd.toFixed(4)}`, sub: `${s.avg_tokens_per_query.toFixed(1)} avg tok (${s.model})` },
      { label: "Latency (p50 / p95)", val: `${s.latency_p50_ms.toFixed(2)} ms`, sub: `p95: ${s.latency_p95_ms.toFixed(2)} ms` },
    ];
    $("#eval-kpis").innerHTML = kpis
      .map(
        (k) => `
        <div class="kpi-card">
          <span class="kpi-label">${esc(k.label)}</span>
          <span class="kpi-value">${esc(k.val)}</span>
          <span class="kpi-sub">${esc(k.sub)}</span>
        </div>`
      )
      .join("");

    // Category bars
    $("#cat-bars").innerHTML = Object.entries(data.by_category)
      .map(([cat, stats]) => {
        const pct = stats.pass_rate * 100;
        return `
          <div class="bar-row" style="grid-template-columns:160px 1fr 82px">
            <span>${esc(cat)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span style="text-align:right">${stats.passed}/${stats.total} (${pct.toFixed(0)}%)</span>
          </div>`;
      })
      .join("");

    // Populate category filter
    const catSel = $("#filter-category");
    catSel.innerHTML =
      `<option value="all">All Categories</option>` +
      Object.keys(data.by_category)
        .map((c) => `<option value="${esc(c)}">${esc(c)}</option>`)
        .join("");

    // Confusion matrix
    const labels = data.confusion_matrix.labels;
    const mat = data.confusion_matrix.matrix;
    let html = `<table class="data-table"><thead><tr><th>Exp \\ Pred</th>`;
    labels.forEach((l) => (html += `<th>${esc(l.replace("refuse_", ""))}</th>`));
    html += `</tr></thead><tbody>`;
    labels.forEach((exp) => {
      html += `<tr><td><strong>${esc(exp)}</strong></td>`;
      labels.forEach((pred) => {
        const val = (mat[exp] && mat[exp][pred]) || 0;
        const cls = val === 0 ? "matrix-zero" : exp === pred ? "matrix-hit" : "matrix-miss";
        html += `<td class="${cls}">${val}</td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    $("#confusion-wrap").innerHTML = html;

    // Cost comparison table
    const costs = data.cost_summary.model_totals_usd || {};
    let costHtml = `<table class="data-table"><thead><tr><th>Model</th><th>Total Eval Cost (${s.total_cases} cases)</th><th>Cost per 1,000 Queries</th><th>Input / Output Tokens</th></tr></thead><tbody>`;
    Object.entries(costs)
      .sort((a, b) => a[1] - b[1])
      .forEach(([m, tot]) => {
        const per1k = (tot / Math.max(s.total_cases, 1)) * 1000;
        costHtml += `<tr>
          <td><strong>${esc(m)}</strong></td>
          <td><code>$${tot.toFixed(6)}</code></td>
          <td><code>$${per1k.toFixed(4)}</code></td>
          <td><code>${data.cost_summary.total_input_tokens.toLocaleString()} / ${data.cost_summary.total_output_tokens.toLocaleString()}</code></td>
        </tr>`;
      });
    costHtml += `</tbody></table>`;
    $("#eval-cost-table").innerHTML = costHtml;

    renderEvalRows();
  }

  function renderEvalRows() {
    if (!evalData) return;
    const status = $("#filter-status").value;
    const cat = $("#filter-category").value;
    const rows = evalData.cases.filter((c) => {
      if (status === "pass" && !c.passed) return false;
      if (status === "fail" && c.passed) return false;
      if (cat !== "all" && c.category !== cat) return false;
      return true;
    });

    $("#eval-tbody").innerHTML = rows
      .map(
        (c) => `
        <tr>
          <td><code>${esc(c.id)}</code></td>
          <td>${esc(c.category)}</td>
          <td>${esc(c.query)}</td>
          <td><code>${esc(c.expected_action)}</code> → <code>${esc(c.actual_action)}</code></td>
          <td><code>${(c.score * 100).toFixed(0)}%</code></td>
          <td><code>${c.usage.total_tokens}</code></td>
          <td><span class="pass-pill ${c.passed ? "ok" : "fail"}">${c.passed ? "PASS" : "FAIL"}</span></td>
        </tr>`
      )
      .join("");
  }

  $("#filter-status").addEventListener("change", renderEvalRows);
  $("#filter-category").addEventListener("change", renderEvalRows);

  loadHealth();
})();
