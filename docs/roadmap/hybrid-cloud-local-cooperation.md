Status: design-notes
Area: agent, providers, context, delegation
Updated: 2027-01-01

# Hybrid Cloud + Local Model Cooperation (Research Direction)

This note captures a research direction for pairing a **frontier cloud model** (main orchestrator, reasoning, planning, implementation) with a **local model** (high-throughput, read-only research/file analysis and summarization) in Kohaku.

> **Current stance:** Do **not** delegate implementation/code editing to local models at this stage—quality is too unreliable. Focus strictly on using local models to offload heavy reading/analysis so the cloud model stays accurate, clean-context, and cost-effective.

## 1. Reference Insight

Summary of the field report from `@jz3654` (heavy systems/database/inference engineering):

- **Subscription vs. API economics:** On flat-rate subscriptions, effective cloud cost per token can be far lower than list API prices (e.g., \$100/mo subscription yielding ~\$4,800/mo API-equivalent quota ≈ 1/48 list price).
- **Scale threshold:** For smaller tasks (roughly 1M–10M total tokens), just let the frontier cloud model handle everything directly. Premature compaction hurts quality—avoid compacting too early (they let context grow toward ~800K before compacting).
- **Role of the local model (large tasks):** Purely high-concurrency, fast reading of code and docs to produce summaries for the main model—**never** implementation.
- **Core invariant:** Keep the main model's context clean and high-signal. This preserves output quality and high prompt-cache hit rates (reported ~99% over long sessions).
- **Isolated review:** Run reviews in a separate subagent/session context so only the review verdict/findings return to the main thread, avoiding unnecessary context bloat.
- **Anti-pattern:** Do not impose human org-chart hierarchies on AI ("new-era mythical man-month"). Provide helper models/tools and let the main model decide when to offload.
- **Adjacent ideas worth checking later:**
  - Turn repeated mistakes into programmatic lint rules to keep context clean.
  - Evaluate smarter compaction approaches (referenced: `billion-context`, `pstack` / `poteto-mode`).

## 2. Core Hypothesis

Giving the main cloud model an optional, read-only **local helper** for broad codebase/document analysis should:

1. Reduce raw file-reading clutter inside the main conversation context.
2. Preserve or improve main-model cache hit rate and reasoning quality on long tasks.
3. Save cloud quota/tokens on large-scale exploration without degrading implementation quality—**provided** the local summaries remain accurate and properly grounded.

### Non-goals (for this phase)

- Local-model code editing / `delegate_task` implementation workers.
- Rigid multi-agent org charts or mandatory routing rules that force delegation on small tasks.
- Automatic model switching inside the main conversation loop (would break prompt caching).

## 3. Alignment with Existing Kohaku Primitives

Kohaku already has the key structural hooks for this pattern:

- **`explore` tool** ([explore.py](../../kohaku/agent/tools/explore.py)): Foreground read-only exploration returning structured `[Explore Findings]` (`summary`, `findings`, `references`, `open_questions`, `searched_areas`) without polluting main context. Already exposes a `preset` parameter to select a configured model preset.
- **`review_work` tool** ([delegation.py](../../kohaku/agent/tools/delegation.py)): Foreground independent read-only review returning `PASS`, `CORRECT`, or `REJECT` evidence. Already exposes `preset` and `harness`.
- **Subagents** ([spawn.py](../../kohaku/agent/tools/spawn.py)): Background/inline subagents for isolated work.

Because `explore` already isolates raw read history and accepts `preset`, prototyping hybrid cooperation may primarily be a **preset configuration, output contract, concurrency, and prompting/evaluation** problem rather than a new orchestration engine.

## 4. Research Questions

### Q1. Summary Faithfulness & Grounding
How do we make local-model summaries trustworthy enough for a cloud model to implement against?
- Require exact file paths, symbol names, and line ranges for every factual claim.
- Preserve short verbatim excerpts for critical signatures, schemas, or error strings.
- Require explicit `open_questions` / "not checked" sections so uncertainty is surfaced rather than smoothed over.
- Evaluate whether a lightweight spot-check rule (main model re-reads key lines before editing) is needed.

### Q2. Offload Decision Boundary (Model-Decided, Not Hard-Coded)
When should the main model use the local helper vs. direct `read_file`/`search`?
- Small, targeted lookups → direct tools (lower latency, zero summarization loss).
- Broad multi-file / large-doc scans → parallel local `explore` passes.
- What tool description and lightweight guidance let the cloud model make good offload decisions on its own?

### Q3. High-Concurrency Read Fan-Out
Local hardware (single/multi-GPU workstations) often benefits from parallel small read-only jobs:
- Should Kohaku support fanning out multiple concurrent read-only local `explore` calls (with bounded concurrency)?
- What chunking strategy works best (per-directory, per-subsystem, or per-question)?
- How does KV-cache / throughput behave on typical local backends (llama.cpp, vLLM, SGLang, Ollama)?

### Q4. Context Cleanliness & Prompt Cache Hit Rate
- Measure main-session cache hit rate, total input/output tokens, and compaction frequency with vs. without local offload.
- Investigate whether Kohaku's current compaction threshold compacts too aggressively on large-context cloud models.

### Q5. Cost Model (Subscription-Aware)
- Track both raw API-equivalent tokens **and** quota/latency tradeoffs.
- Identify the task-size crossover point where local offload actually saves net wall-clock time or quota compared to cloud-only.

### Q6. Failure Modes & Fallback
- What happens when the local endpoint is offline, slow, or hits its context window?
- How should partial/low-confidence results be flagged so the main model escalates cleanly to direct reads or a cloud `explore` preset?

### Q7. Adjacent Follow-Ups
- **Isolated `review_work`:** Defaulting `review_work` to an independent context/preset (possibly a separate cloud model) so review never bloats the main session.
- **Compaction research:** Review `billion-context` and `pstack` / `poteto-mode` concepts to see what applies to Kohaku's compaction pipeline.
- **Lint-as-context-hygiene:** Converting repeated agent mistakes into deterministic checks instead of long prompt reminders.

## 5. Research Notes on Referenced Tools

Quick survey of the tools/skills mentioned in `@jz3654`'s post and what Kohaku can borrow from each:

### `pstack` / `/poteto-mode`
- Open-source engineering skill pack by Lauren Tan (*poteto*) designed as an opinionated rigor harness for AI coding agents.
- **Key ideas:**
  - `/poteto-mode` routes a natural-language goal to one of 20+ structured task playbooks (bug fix, refactor, feature, perf analysis).
  - Copies playbook steps verbatim into a **strict, verifiable task list**—steps cannot be silently dropped without recorded rationale.
  - Verification-first discipline: reproduce bugs before editing, minimal scoped diffs (*Laziness Protocol*), proof-of-life checks, and modular skills (`/how`, `/why`, `/architect`, `/arena`, `/interrogate`).
- **Relevance to Kohaku:** Complements Kohaku's existing `plan` / live-checklist work and `review_work`. Rather than bloating system prompts with reminders, enforce repeated-mistake checks via deterministic lints/playbooks.

### `billion-context` (`bili`)
- Open-source, model-driven, **reversible** context-compression proxy/plugin ecosystem for long-running coding agents.
- **Key ideas:**
  - Replaces blind truncation / forced background summarization with **4 explicit model tools**: `compress`, `decompress`, `search_context`, `status`.
  - **Multi-tier hierarchical summaries** (Tier 1 → Tier 2 → Tier 3) keep active context lean while retaining cumulative history.
  - **Selective protection & searchability:** protects user messages, critical tool blocks, and working set; model can search or decompress older spans when exact detail is needed.
  - Preserves high prefix-cache hit rates (reported ~95–97%).
- **Relevance to Kohaku:** Strongly worth investigating for `kohaku/context/` compaction—instead of a single lossy one-way compaction pass, expose reversible/searchable folded spans so the main model stays accurate on long sessions.

### `omp` (`oh-my-pi`)
- Open-source, batteries-included terminal coding harness (fork of minimalist `pi`) with LSP/DAP integration, tree-sitter, fast search, and **model-role matrices** (assigning different models to coding, planning, advisor/review roles).
- **Relevance to Kohaku:** Validates the **role-based model preset** approach—binding different models/presets to `explore`, `plan_task`, and `review_work` rather than building rigid human org charts.

## 6. Kohaku Codebase Findings (Current State vs. Gaps)

Grounded inspection of Kohaku across the three research areas:

### A. Local Read-Only `explore` & Role-Based Routing (`omp`-style)
- **Already present:**
  - `model_presets` and `superagent.model_routing` (`main_assistant`, `role_defaults` for `planning`, `coding`, `research`, `writing`) in `kohaku/config/schema.py`.
  - `ForegroundAgentManager.run_explore()` in `kohaku/agent/delegation.py` runs read-only behind `self._explore_gate` (`max_parallel_explore_agents: int = 2`), accepts `preset`, enforces `---EXPLORE--- ... ---END---` JSON output, and falls back to `partial: True` when malformed.
  - `review_work` in `kohaku/agent/tools/delegation.py` already runs isolated read-only review returning `PASS`/`CORRECT`/`REJECT`.
- **Gaps to address:**
  - No dedicated default mapping for the `explorer` role (caller must explicitly pass `preset=...`, or we need to wire a role default).
  - `max_parallel_explore_agents` defaults to `2`; high-concurrency local inference workstations may benefit from higher bounded limits (e.g., 4–8).
  - `run_explore`'s JSON contract (`findings`, `references`) does not yet require `path:line-range` citations, short verbatim snippets, or explicit "not checked" areas—essential to keep weaker local models trustworthy.
  - No automatic health-check / fallback path when a local preset is offline or hits its context window.

### B. Context Compaction (`billion-context`-style)
- **Already present:**
  - `SourceCompactionConfig` in `kohaku/config/schema.py`: defaults `pressure_trigger_ratio=0.80`, `target_ratio=0.50`, `idle_timeout_seconds=45.0`, `overall_timeout_seconds=120.0`, `summary_generation_tokens=None`.
  - `CompactionEngine.compact_source_request()` in `kohaku/context/compaction.py` already checks `dependencies_present` and `_has_active_retrieval_schema` before compacting dependency-bearing checkpoints.
  - `TokenMeter` in `kohaku/context/budget.py` tracks incremental prompt usage via `PromptUsageAnchor` (prefix-digest aware).
- **Gaps to address:**
  - Compaction is engine-triggered at 80% → 50% rather than **model-driven and reversible** (`compress`, `decompress`, `search_context`, `status` tools).
  - No multi-tier hierarchical folding (Tier 1 → Tier 2 → Tier 3) with exact-span retrieval when the model needs raw historical details.
  - Rewriting prefix history breaks prompt caching; evaluate tuning `pressure_trigger_ratio` / `target_ratio` and selective span folding on large-context cloud models.

### C. Playbooks & Lint-as-Context-Hygiene (`pstack` / `/poteto-mode`-style)
- **Already present:**
  - `kohaku/skills/` uses OpenClaw-style `SKILL.md` skills (currently domain-focused: `github`, `webapp-testing`, `mobile-dogfood`, `skill-creator`, etc.).
  - `update_plan` (`kohaku/agent/tools/plan.py`, `mode="on"` by default) provides a live checklist capped at `MAX_PLAN_ITEMS`.
- **Gaps to address:**
  - No core engineering-rigor playbooks (bug-fix repro-first, minimal-diff feature, refactor, perf investigation) shipped as built-in skills.
  - `update_plan` does not enforce verbatim playbook steps or require explicit rationale when skipping verification gates.
  - No lightweight habit/workflow for converting repeated agent mistakes into deterministic checks (lint/tests) instead of longer prompt instructions.

## 7. Minimal Future Evaluation Plan

Before building dedicated UI or complex routing, run a small benchmark on 3–5 real repository tasks across sizes (small / medium / large):

1. **Baselines:**
   - Cloud-only (direct tools + optional cloud `explore`).
   - Cloud main + local `explore` preset (read-only).
2. **Metrics:**
   - Task correctness / test pass rate.
   - Summary defect rate (claims contradicted by actual files).
   - Main-model context growth & cache hit rate.
   - Total cloud tokens consumed (input, cached, output).
   - Wall-clock latency.
3. **Exit criteria for productizing:**
   - On large tasks, meaningfully lowers main-context bloat / cloud token spend with negligible drop in task accuracy and acceptable latency.
