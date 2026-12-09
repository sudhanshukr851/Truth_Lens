// TruthLens front-end logic
// Core behaviour (checking news, showing result + why-flagged, history table
// with delete/clear, the stats bar, and the real-news lookup) is unchanged
// from the original build. Everything below the "UI ENHANCEMENTS" marker is
// new: word/char counters, paste/clear, theme toggle, mobile nav, reveal
// animations, a stats doughnut chart, and history search/sort/export.

const newsInput = document.getElementById("newsInput");
const checkBtn = document.getElementById("checkBtn");
const errorMsg = document.getElementById("errorMsg");

const resultSection = document.getElementById("resultSection");
const resultBox = document.getElementById("resultBox");
const resultLabel = document.getElementById("resultLabel");
const resultConfidence = document.getElementById("resultConfidence");
const confidenceBarFill = document.getElementById("confidenceBarFill");

const whyFlagged = document.getElementById("whyFlagged");
const matchedKeywordsEl = document.getElementById("matchedKeywords");
const findRealNewsBtn = document.getElementById("findRealNewsBtn");

const verificationBox = document.getElementById("verificationBox");
const verificationLabel = document.getElementById("verificationLabel");
const verificationNote = document.getElementById("verificationNote");
const verificationSources = document.getElementById("verificationSources");

const historyBody = document.getElementById("historyBody");
const historyEmpty = document.getElementById("historyEmpty");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");

const statTotal = document.getElementById("statTotal");
const statReal = document.getElementById("statReal");
const statFake = document.getElementById("statFake");
const statUnverified = document.getElementById("statUnverified");

let lastSearchQuery = "";
let lastHistoryData = []; // kept in memory for client-side search/sort/export

async function checkNews() {
  const text = newsInput.value.trim();
  errorMsg.textContent = "";

  if (!text) {
    errorMsg.textContent = "Please enter some news text before checking.";
    return;
  }

  checkBtn.disabled = true;
  setCheckBtnLoading(true);
  setScanning(true);

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ news_text: text })
    });

    const data = await res.json();

    if (!res.ok) {
      errorMsg.textContent = data.error || "Something went wrong.";
      return;
    }

    showResult(data);
    loadHistory();
    loadStats();
  } catch (err) {
    errorMsg.textContent = "Could not connect to the server.";
  } finally {
    checkBtn.disabled = false;
    setCheckBtnLoading(false);
    setScanning(false);
  }
}

function showResult(data) {
  resultSection.classList.remove("hidden");

  const classification = data.classification || {};
  const verification = data.verification || {};

  // ---------- ML classification panel ----------
  const label = classification.label || data.result;
  resultBox.classList.remove("real", "fake", "unverified", "uncertain");
  resultBox.classList.add(label.toLowerCase() === "uncertain" ? "unverified" : label.toLowerCase());

  if (label === "Fake") {
    resultLabel.textContent = "Fake News";
  } else if (label === "Uncertain") {
    resultLabel.textContent = "Uncertain";
  } else {
    resultLabel.textContent = "Real News";
  }

  resultConfidence.textContent = `Confidence: ${classification.confidence}%`;

  confidenceBarFill.style.width = "0%";
  confidenceBarFill.classList.remove("real", "fake", "unverified", "uncertain");
  confidenceBarFill.classList.add(label.toLowerCase() === "uncertain" ? "unverified" : label.toLowerCase());
  setTimeout(() => { confidenceBarFill.style.width = classification.confidence + "%"; }, 50);

  const keywords = classification.matched_keywords || [];
  if (keywords.length > 0) {
    whyFlagged.classList.remove("hidden");
    matchedKeywordsEl.innerHTML = "";
    keywords.forEach(kw => {
      const tag = document.createElement("span");
      tag.className = "keyword-tag";
      tag.textContent = kw;
      matchedKeywordsEl.appendChild(tag);
    });
  } else {
    whyFlagged.classList.add("hidden");
  }

  lastSearchQuery = verification.search_query || data.search_query || "";
  renderResultMeta(data, label);

  // ---------- Live verification panel (independent of the ML result) ----------
  showVerification(verification);

  findRealNewsBtn.classList.toggle("hidden", !lastSearchQuery);

  resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function showVerification(verification) {
  if (!verification || !verification.status) {
    verificationBox.classList.add("hidden");
    verificationNote.textContent = "";
    verificationSources.classList.add("hidden");
    verificationSources.innerHTML = "";
    return;
  }

  verificationBox.classList.remove("hidden");
  verificationBox.classList.remove("real", "fake", "unverified");
  const statusTone = {
    "Verified / Supported": "real",
    "Contradicted": "fake",
    "Insufficient Evidence": "unverified",
    "Unavailable": "unverified",
  }[verification.status] || "unverified";
  verificationBox.classList.add(statusTone);

  verificationLabel.textContent = verification.status;
  verificationNote.textContent = verification.note || "";

  const sources = verification.sources || [];
  verificationSources.innerHTML = "";

  if (sources.length === 0) {
    verificationSources.classList.add("hidden");
    return;
  }

  verificationSources.classList.remove("hidden");
  sources.forEach(article => {
    const card = document.createElement("a");
    card.className = "news-card";
    card.href = article.link || "#";
    card.target = "_blank";
    card.rel = "noopener noreferrer";

    const metaParts = [];
    if (article.source) metaParts.push(`<span class="news-card-source">${escapeHtml(article.source)}</span>`);
    if (article.pub_date) metaParts.push(`<span class="article-dot">•</span><span class="news-card-date">${escapeHtml(article.pub_date)}</span>`);

    card.innerHTML = `
      ${article.image ? `<img class="news-card-image" src="${escapeHtml(article.image)}" alt="" onerror="this.style.display='none'" />` : ""}
      <div class="news-card-body">
        <div class="news-card-title">${escapeHtml(article.title || "")}</div>
        ${article.description ? `<div class="news-card-desc">${escapeHtml(article.description)}</div>` : ""}
        <div class="news-card-meta">${metaParts.join("")}</div>
        <span class="news-card-readmore">Read More</span>
      </div>
    `;
    verificationSources.appendChild(card);
  });
}

if (findRealNewsBtn) {
  findRealNewsBtn.addEventListener("click", () => {
    if (!lastSearchQuery) return;
    // opens in a fresh tab so the person's current check stays put
    const url = "/related-news?q=" + encodeURIComponent(lastSearchQuery);
    window.open(url, "_blank");
  });
}

async function loadHistory() {
  try {
    const res = await fetch("/history");
    const data = await res.json();

    lastHistoryData = data;
    renderHistoryTable(getFilteredSortedHistory());
  } catch (err) {
    console.error("Failed to load history", err);
  }
}

async function deleteHistoryItem(id) {
  try {
    await fetch(`/history/${id}`, { method: "DELETE" });
    loadHistory();
    loadStats();
  } catch (err) {
    console.error("Failed to delete history item", err);
  }
}

if (clearHistoryBtn) {
  clearHistoryBtn.addEventListener("click", async () => {
    if (!confirm("Clear your entire check history? This can't be undone.")) return;
    try {
      await fetch("/history/clear", { method: "POST" });
      loadHistory();
      loadStats();
    } catch (err) {
      console.error("Failed to clear history", err);
    }
  });
}

async function loadStats() {
  try {
    const res = await fetch("/stats");
    const data = await res.json();
    animateStatValue(statTotal, data.total);
    animateStatValue(statReal, data.real);
    animateStatValue(statFake, data.fake);
    animateStatValue(statUnverified, data.unverified);
    renderStatsChart(data);
  } catch (err) {
    console.error("Failed to load stats", err);
  }
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

if (checkBtn) {
  checkBtn.addEventListener("click", checkNews);
}
window.addEventListener("DOMContentLoaded", () => {
  if (historyBody) loadHistory();
  if (statTotal) loadStats();
});


// =====================================================================
// UI ENHANCEMENTS (new — purely presentational, no backend changes)
// =====================================================================

/* ---------- mobile nav toggle ---------- */
(function initMobileNav() {
  const toggle = document.getElementById("navToggle");
  const links = document.getElementById("navLinks");
  if (!toggle || !links) return;

  toggle.addEventListener("click", () => {
    const open = links.classList.toggle("open");
    toggle.classList.toggle("open", open);
    toggle.setAttribute("aria-expanded", String(open));
  });

  links.querySelectorAll("a").forEach(a => {
    a.addEventListener("click", () => {
      links.classList.remove("open");
      toggle.classList.remove("open");
      toggle.setAttribute("aria-expanded", "false");
    });
  });
})();

/* ---------- theme toggle (persisted) ---------- */
(function initTheme() {
  const toggle = document.getElementById("themeToggle");
  const root = document.documentElement;
  const stored = localStorage.getItem("truthlens-theme");

  if (stored) root.setAttribute("data-theme", stored);

  if (!toggle) return;

  updateThemeIcon();

  toggle.addEventListener("click", () => {
    const current = root.getAttribute("data-theme") === "light" ? "light" : "dark";
    const next = current === "light" ? "dark" : "light";
    if (next === "dark") {
      root.removeAttribute("data-theme");
    } else {
      root.setAttribute("data-theme", "light");
    }
    localStorage.setItem("truthlens-theme", next);
    updateThemeIcon();
  });

  function updateThemeIcon() {
    const isLight = root.getAttribute("data-theme") === "light";
    // Button shows the theme you'd switch TO.
    toggle.textContent = isLight ? "Dark" : "Light";
    toggle.setAttribute("aria-label", isLight ? "Switch to dark theme" : "Switch to light theme");
  }
})();

/* ---------- scroll-reveal animations ---------- */
(function initReveal() {
  const targets = document.querySelectorAll(".reveal, .reveal-scale");
  if (!targets.length) return;

  if (!("IntersectionObserver" in window)) {
    targets.forEach(t => t.classList.add("is-visible"));
    return;
  }

  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.classList.add("is-visible");
        observer.unobserve(entry.target);
      }
    });
  }, { threshold: 0.12 });

  targets.forEach(t => observer.observe(t));
})();

/* ---------- ripple effect on primary/secondary/danger buttons ---------- */
(function initRipples() {
  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".btn-primary, .btn-secondary, .btn-danger, .btn-ghost");
    if (!btn) return;

    const rect = btn.getBoundingClientRect();
    const ripple = document.createElement("span");
    const size = Math.max(rect.width, rect.height);
    ripple.className = "ripple";
    ripple.style.width = ripple.style.height = size + "px";
    ripple.style.left = (e.clientX - rect.left - size / 2) + "px";
    ripple.style.top = (e.clientY - rect.top - size / 2) + "px";
    btn.appendChild(ripple);
    setTimeout(() => ripple.remove(), 650);
  });
})();

/* ---------- hero "Start Detection" CTA smooth scroll ---------- */
(function initHeroCta() {
  const cta = document.getElementById("startDetectionBtn");
  const target = document.getElementById("detectSection");
  if (!cta || !target) return;
  cta.addEventListener("click", () => {
    target.scrollIntoView({ behavior: "smooth", block: "start" });
    setTimeout(() => newsInput && newsInput.focus(), 400);
  });
})();

/* ---------- word / character counters ---------- */
(function initCounters() {
  const wordCountEl = document.getElementById("wordCount");
  const charCountEl = document.getElementById("charCount");
  if (!newsInput || !wordCountEl || !charCountEl) return;

  function update() {
    const text = newsInput.value;
    const words = text.trim() ? text.trim().split(/\s+/).length : 0;
    wordCountEl.textContent = `${words} word${words === 1 ? "" : "s"}`;
    charCountEl.textContent = `${text.length} char${text.length === 1 ? "" : "s"}`;
  }

  newsInput.addEventListener("input", update);
  update();
})();

/* ---------- paste / clear buttons for the textarea ---------- */
(function initTextareaTools() {
  const pasteBtn = document.getElementById("pasteBtn");
  const clearBtn = document.getElementById("clearBtn");
  if (!newsInput) return;

  if (pasteBtn) {
    pasteBtn.addEventListener("click", async () => {
      try {
        const text = await navigator.clipboard.readText();
        newsInput.value = text;
        newsInput.dispatchEvent(new Event("input"));
        newsInput.focus();
      } catch (err) {
        errorMsg.textContent = "Couldn't read the clipboard — paste manually instead (Ctrl/Cmd+V).";
      }
    });
  }

  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      newsInput.value = "";
      newsInput.dispatchEvent(new Event("input"));
      newsInput.focus();
      errorMsg.textContent = "";
    });
  }
})();

/* ---------- loading state on the Check button + scanning glow ---------- */
function setCheckBtnLoading(isLoading) {
  if (!checkBtn) return;
  if (isLoading) {
    checkBtn.dataset.originalText = checkBtn.textContent;
    checkBtn.innerHTML = '<span class="spinner"></span> Analyzing…';
  } else {
    checkBtn.textContent = checkBtn.dataset.originalText || "Check News";
  }
}

function setScanning(isScanning) {
  const card = document.getElementById("detectCard");
  if (card) card.classList.toggle("scanning", isScanning);
}

/* ---------- extra result meta: risk level, suggested action, timestamp ----------
   These are computed client-side from the fields the API already returns
   (result + confidence) — no new backend data, just clearer presentation. */
function renderResultMeta(data) {
  const row = document.getElementById("resultMetaRow");
  if (!row) return;

  let risk = "Low";
  let action = "Safe to read and share as-is.";

  if (data.result === "Fake") {
    risk = data.confidence >= 80 ? "High" : "Elevated";
    action = "Avoid sharing — verify with the related coverage below first.";
  } else if (data.result === "Unverified") {
    risk = "Unclear";
    action = "No live match found — cross-check with a trusted outlet before trusting this.";
  } else {
    risk = data.confidence >= 80 ? "Low" : "Worth a second look";
    action = "Looks credible, but always good practice to check the source.";
  }

  const now = new Date();
  const timestamp = now.toLocaleString(undefined, {
    hour: "2-digit", minute: "2-digit", day: "2-digit", month: "short"
  });

  row.innerHTML = `
    <div class="result-meta-card">
      <span class="result-meta-label">Risk level</span>
      <span class="result-meta-value">${risk}</span>
    </div>
    <div class="result-meta-card">
      <span class="result-meta-label">Source</span>
      <span class="result-meta-value">${data.source === "ml_model" ? "ML model" : data.source === "live_news_match" ? "Live match" : "Unverified"}</span>
    </div>
    <div class="result-meta-card">
      <span class="result-meta-label">Checked at</span>
      <span class="result-meta-value">${timestamp}</span>
    </div>
  `;
  row.classList.remove("hidden");

  const actionEl = document.getElementById("resultAction");
  if (actionEl) actionEl.textContent = action;
}

/* ---------- animated counters for the stats bar ---------- */
function animateStatValue(el, target) {
  if (!el) return;
  const end = Number(target) || 0;
  const start = Number(el.dataset.value || 0);
  const duration = 600;
  const startTime = performance.now();

  function tick(now) {
    const progress = Math.min((now - startTime) / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    const value = Math.round(start + (end - start) * eased);
    el.textContent = value;
    if (progress < 1) {
      requestAnimationFrame(tick);
    } else {
      el.dataset.value = end;
    }
  }
  requestAnimationFrame(tick);
}

/* ---------- stats doughnut chart (Chart.js, uses the same /stats data) ---------- */
let statsChartInstance = null;
function renderStatsChart(data) {
  const canvas = document.getElementById("statsChart");
  const legend = document.getElementById("statsChartLegend");
  const emptyMsg = document.getElementById("statsChartEmpty");
  if (!canvas || typeof Chart === "undefined") return;

  const total = data.total || 0;
  if (total === 0) {
    canvas.classList.add("hidden");
    if (emptyMsg) emptyMsg.classList.remove("hidden");
    if (legend) legend.innerHTML = "";
    return;
  }
  canvas.classList.remove("hidden");
  if (emptyMsg) emptyMsg.classList.add("hidden");

  const values = [data.real, data.fake, data.unverified];
  const labels = ["Real", "Fake", "Unverified"];
  const colors = ["#22c55e", "#ef4444", "#f59e0b"];

  if (statsChartInstance) {
    statsChartInstance.data.datasets[0].data = values;
    statsChartInstance.update();
  } else {
    statsChartInstance = new Chart(canvas.getContext("2d"), {
      type: "doughnut",
      data: {
        labels,
        datasets: [{ data: values, backgroundColor: colors, borderWidth: 0, hoverOffset: 6 }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "68%",
        plugins: { legend: { display: false }, tooltip: { enabled: true } }
      }
    });
  }

  if (legend) {
    legend.innerHTML = labels.map((label, i) => `
      <div class="legend-row">
        <span class="legend-dot" style="background:${colors[i]}"></span>
        ${label}
        <strong>${values[i]}</strong>
      </div>
    `).join("");
  }
}

/* ---------- history: render, search, sort, export ---------- */
let historySort = { key: "id", dir: "desc" };
let historySearchTerm = "";

function getFilteredSortedHistory() {
  let rows = [...lastHistoryData];

  if (historySearchTerm) {
    const q = historySearchTerm.toLowerCase();
    rows = rows.filter(r =>
      (r.news_text || "").toLowerCase().includes(q) ||
      (r.result || "").toLowerCase().includes(q)
    );
  }

  rows.sort((a, b) => {
    let va = a[historySort.key];
    let vb = b[historySort.key];
    if (typeof va === "string") va = va.toLowerCase();
    if (typeof vb === "string") vb = vb.toLowerCase();
    if (va < vb) return historySort.dir === "asc" ? -1 : 1;
    if (va > vb) return historySort.dir === "asc" ? 1 : -1;
    return 0;
  });

  return rows;
}

function renderHistoryTable(data) {
  historyBody.innerHTML = "";

  if (data.length === 0) {
    historyEmpty.classList.remove("hidden");
  } else {
    historyEmpty.classList.add("hidden");
  }

  data.forEach(item => {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td class="truncate" title="${escapeHtml(item.news_text)}">${escapeHtml(item.news_text)}</td>
      <td><span class="tag ${item.result.toLowerCase()}">${item.result}</span></td>
      <td>${item.confidence}%</td>
      <td>${item.checked_on}</td>
      <td><button class="row-delete-btn" data-id="${item.id}" title="Delete this entry">&times;</button></td>
    `;
    historyBody.appendChild(row);
  });

  document.querySelectorAll(".row-delete-btn").forEach(btn => {
    btn.addEventListener("click", () => deleteHistoryItem(btn.dataset.id));
  });
}

(function initHistoryToolbar() {
  const searchInput = document.getElementById("historySearch");
  const exportBtn = document.getElementById("exportCsvBtn");
  const sortableHeaders = document.querySelectorAll("th[data-sort]");

  if (searchInput) {
    searchInput.addEventListener("input", (e) => {
      historySearchTerm = e.target.value.trim();
      renderHistoryTable(getFilteredSortedHistory());
    });
  }

  sortableHeaders.forEach(th => {
    th.addEventListener("click", () => {
      const key = th.dataset.sort;
      if (historySort.key === key) {
        historySort.dir = historySort.dir === "asc" ? "desc" : "asc";
      } else {
        historySort = { key, dir: "asc" };
      }
      sortableHeaders.forEach(h => h.querySelector(".sort-arrow") && (h.querySelector(".sort-arrow").textContent = ""));
      const arrow = th.querySelector(".sort-arrow");
      if (arrow) arrow.textContent = historySort.dir === "asc" ? "↑" : "↓";
      renderHistoryTable(getFilteredSortedHistory());
    });
  });

  if (exportBtn) {
    exportBtn.addEventListener("click", () => {
      const rows = getFilteredSortedHistory();
      if (!rows.length) return;
      const header = ["ID", "News Text", "Result", "Confidence", "Checked On"];
      const csvRows = rows.map(r => [
        r.id,
        `"${(r.news_text || "").replace(/"/g, '""')}"`,
        r.result,
        r.confidence,
        r.checked_on
      ].join(","));
      const csv = [header.join(","), ...csvRows].join("\n");
      const blob = new Blob([csv], { type: "text/csv" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "truthlens-history.csv";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    });
  }
})();
