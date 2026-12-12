const PIPELINE_STAGES = {
  indexer: {
    title: "Single-Backbone Dual-Purpose AST Indexing",
    summary:
      "Parses Python, JS, TS, HTML, and CSS into semantic AST nodes and cross-language call-graph edges, running one lm_head-free forward pass to emit both normalized embeddings and .safetensors KV-caches.",
    module: "src/indexer/dual_encoder.py",
    tensor: "Output: [1, 1536] emb + 15-layer MQA KV",
  },
  rope: {
    title: "RoPE-Aligned KV-Cache RAG & Hybrid SWA Stitching",
    summary:
      "Retrieves top-K semantic AST nodes plus multi-hop call-graph dependencies, enforces VRAM limits, and stitches pre-computed KV-caches via per-layer RoPE phase shifting and SWA causal-mask alignment.",
    module: "src/core/rope_utils.py + src/retrieval/kv_rag_engine.py",
    tensor: "Rotation: R(Theta, p + Delta) = R(Theta, Delta) R(Theta, p)",
  },
  planner: {
    title: "Training-Free Latent Planner (Soft-Embedding + Soft-PLE)",
    summary:
      "Reasons continuously in vector space without text decoding via Soft-Embedding Blending and Top-K Sparse Soft Per-Layer Embeddings (E_PLE), with optional raw-code KV eviction.",
    module: "src/agents/latent_planner.py",
    tensor: "E_latent = Softmax(h_last W_lm^T / tau) W_embed",
  },
  coder: {
    title: "Universal Discrete Coder (Strict Syntax Boundary)",
    summary:
      "Attaches lm_head exclusively at the final code-generation boundary with automatic apply_chat_template formatting, multi-EOS stop handling, and repetition penalty.",
    module: "src/agents/discrete_coder.py",
    tensor: "Mode: discrete decoding (temp <= 0.1, rep_penalty=1.1)",
  },
  verifier: {
    title: "Isolated Sandbox Verifier & Traceback-to-KV Loop",
    summary:
      "Executes generated code against unit tests in an isolated subprocess with timeouts and encodes failure tracebacks back into the shared KV-cache for latent self-correction.",
    module: "src/agents/sandbox_verifier.py",
    tensor: "Feedback: Traceback -> KV-Cache -> LatentPlanner retry",
  },
};

const BENCHMARK_SCENARIOS = {
  complex: {
    bars: [
      { label: "TTFT (ms) — Lower is better", base: 9726.2, ulma: 939.4, unit: "ms" },
      { label: "E2E Latency (ms, 192 tok)", base: 27645.3, ulma: 19948.0, unit: "ms" },
      { label: "Peak VRAM (GB)", base: 3.36, ulma: 3.08, unit: "GB" },
    ],
    rows: [
      ["Time-to-First-Token (TTFT)", "9,726.2 ms", "939.4 ms", "10.35× faster (-90.3%)"],
      ["End-to-End Latency (192 tok)", "27,645.3 ms", "19,948.0 ms", "1.39× faster (-27.8%)"],
      ["Peak VRAM Footprint", "3.36 GB", "3.08 GB", "-8.3% VRAM"],
      ["Offline Repo Indexing (src/)", "27.05 s (215 chunks)", "17.65 s (99 AST nodes)", "1.53× faster"],
    ],
  },
  core: {
    bars: [
      { label: "TTFT (ms) — Lower is better", base: 3580.0, ulma: 753.1, unit: "ms" },
      { label: "E2E Latency (ms, 64 tok)", base: 9072.4, ulma: 6482.1, unit: "ms" },
      { label: "Peak VRAM (GB)", base: 3.36, ulma: 2.94, unit: "GB" },
    ],
    rows: [
      ["Time-to-First-Token (TTFT)", "3,580.0 ms", "753.1 ms", "4.75× faster (-79.0%)"],
      ["End-to-End Latency (64 tok)", "9,072.4 ms", "6,482.1 ms", "1.40× faster (-28.6%)"],
      ["Peak VRAM Footprint", "3.36 GB", "2.94 GB", "-12.4% VRAM"],
      ["Index Units (src/core)", "75 text chunks", "38 AST nodes", "1.97× fewer units"],
    ],
  },
  ple: {
    bars: [
      { label: "E2E Solve Latency (ms)", base: 58970.0, ulma: 6560.0, unit: "ms" },
      { label: "Peak VRAM (GB)", base: 6.16, ulma: 2.91, unit: "GB" },
    ],
    rows: [
      ["E2E Solve (64 tok + 3 latent)", "58,970 ms (CPU PLE)", "6,560 ms (4-Bit GPU PLE)", "9.0× faster"],
      ["AST Indexing (2 nodes)", "2,540 ms", "670 ms", "3.8× faster"],
      ["Peak VRAM Footprint", "6.16 GB", "2.91 GB", "-52.8% VRAM"],
      ["CPU Offload", "4.7 GB PLE on CPU", "0% CPU (100% GPU)", "Zero PCIe bottleneck"],
    ],
  },
};

function initThemeToggle() {
  const toggleBtn = document.getElementById("theme-toggle");
  const metaTag = document.querySelector('meta[name="color-scheme"]');
  if (!toggleBtn || !metaTag) return;

  const getSystemScheme = () =>
    window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";

  const applyStored = (value) => {
    metaTag.content = value || "light dark";
  };

  toggleBtn.addEventListener("click", () => {
    let stored = null;
    try {
      stored = localStorage.getItem("color-scheme");
    } catch (_) {}
    const rendered = stored || getSystemScheme();
    const target = rendered === "dark" ? "light" : "dark";
    const system = getSystemScheme();

    try {
      if (target === system) {
        localStorage.removeItem("color-scheme");
        applyStored(null);
      } else {
        localStorage.setItem("color-scheme", target);
        applyStored(target);
      }
    } catch (_) {
      applyStored(target === system ? null : target);
    }
  });

  window.addEventListener("storage", (event) => {
    if (event.key === "color-scheme") {
      applyStored(event.newValue);
    }
  });
}

function initPipelineExplorer() {
  const buttons = document.querySelectorAll(".stage-btn");
  const titleEl = document.getElementById("stage-title");
  const summaryEl = document.getElementById("stage-summary");
  const moduleEl = document.getElementById("stage-module");
  const tensorEl = document.getElementById("stage-tensor");
  if (!buttons.length || !titleEl || !summaryEl || !moduleEl || !tensorEl) return;

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.stage;
      const stage = PIPELINE_STAGES[key];
      if (!stage) return;

      buttons.forEach((b) => {
        b.classList.remove("is-active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("is-active");
      btn.setAttribute("aria-selected", "true");

      titleEl.textContent = stage.title;
      summaryEl.textContent = stage.summary;
      moduleEl.textContent = stage.module;
      tensorEl.textContent = stage.tensor;
    });
  });
}

function renderScenario(scenarioKey) {
  const scenario = BENCHMARK_SCENARIOS[scenarioKey];
  const chartEl = document.getElementById("chart-bars");
  const tbodyEl = document.getElementById("benchmark-tbody");
  if (!scenario || !chartEl || !tbodyEl) return;

  chartEl.innerHTML = "";
  scenario.bars.forEach((item) => {
    const maxVal = Math.max(item.base, item.ulma, 1);
    const basePct = Math.max(4, (item.base / maxVal) * 100);
    const ulmaPct = Math.max(4, (item.ulma / maxVal) * 100);

    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-row-head">
        <span>${item.label}</span>
        <span>Baseline: ${item.base} ${item.unit} · ULMA-RAG: ${item.ulma} ${item.unit}</span>
      </div>
      <div class="bar-track"><div class="bar-fill-baseline" style="width:${basePct.toFixed(1)}%"></div></div>
      <div class="bar-track"><div class="bar-fill-ulma" style="width:${ulmaPct.toFixed(1)}%"></div></div>
    `;
    chartEl.appendChild(row);
  });

  tbodyEl.innerHTML = "";
  scenario.rows.forEach(([metric, baseVal, ulmaVal, gain]) => {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = metric;
    tr.appendChild(th);

    [baseVal, ulmaVal, gain].forEach((cellVal) => {
      const td = document.createElement("td");
      td.textContent = cellVal;
      tr.appendChild(td);
    });
    tbodyEl.appendChild(tr);
  });
}

function initBenchmarkSwitcher() {
  const buttons = document.querySelectorAll(".scenario-btn");
  if (!buttons.length) return;

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.scenario;
      buttons.forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      renderScenario(key);
    });
  });

  renderScenario("complex");
}

document.addEventListener("DOMContentLoaded", () => {
  initThemeToggle();
  initPipelineExplorer();
  initBenchmarkSwitcher();
});
