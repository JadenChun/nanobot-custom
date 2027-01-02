Status: design-notes
Area: agent, context, delegation, skills
Updated: 2027-01-01

# Open-Source Agent Skills & Harness Study: `pstack`, `billion-context`, `oh-my-pi`

Deep-dive learning notes on the three open-source ecosystems referenced in our [hybrid cloud + local cooperation direction](hybrid-cloud-local-cooperation.md). The goal is to understand **how they actually work** so Kohaku can borrow the right mechanisms instead of surface-level ideas.

---

## 1. `pstack` & `/poteto-mode` (Lauren Tan / `@poteto`)

- **Problem it solves:** AI coding agents write lots of code fast, but routinely skip engineering rigor—editing before reproducing bugs, inventing unnecessary abstractions, skipping verification, and producing "slop" diffs that degrade repositories at scale.
- **Mental model:** An opinionated, **verification-first workflow harness** built as composable skills and playbooks (originally for Cursor, portable to Claude Code and other harnesses).

### How It Actually Works

1. **`/poteto-mode` as the front-door router:**
   - Instead of forcing humans to remember 20+ slash commands, you give `/poteto-mode` a natural-language goal plus a **pass/fail condition**.
   - It matches the goal to one of **~23 structured task playbooks** (bug fix, feature, refactor, migration, perf analysis, autopilot, etc.).
   - It copies the playbook's sequential steps **verbatim into a strict todo list**. Steps cannot be silently dropped or shortcut—if a step is bypassed, the rationale must be explicitly recorded.
   - It can delegate code-writing to a specialized subagent (`poteto-agent`) so the parent thread stays clean and in control of the playbook/todo tracker.

2. **Core steering principles (~24 principles):**
   - **Laziness Protocol:** Bias toward deletion and the absolute smallest change that solves the problem. Explicitly resist over-abstraction, unnecessary wrapper layers, and speculative cleanups.
   - **Prove It Works:** Verification-first standard. Success requires real artifact evidence (actual command output, logs, failing-then-passing test, or UI interaction)—never assuming a build/compile means the behavior works.
   - **Fix Root Causes:** For bugs, force reproduction *before* touching production code.

3. **Specialized composable skills:**
   - `/how` & `/why` — trace code behavior and historical rationale before changing it.
   - `/architect` — define data structures and boundaries before writing feature code.
   - `/arena` — compare multiple design variants or independent attempts side-by-side.
   - `/interrogate` — adversarial review step that spawns independent reviewer(s) to try to break changes and demand proof against real code logic before shipping.

4. **Context hygiene connection (`@jz3654`'s note):**
   - Repeated agent mistakes shouldn't become longer system-prompt lectures; they should be codified as **deterministic lint rules / checks** that fail programmatically.

### Key Lessons for Kohaku

- **Borrow:**
  - Strict, goal + pass-condition entry framing for hard tasks.
  - Small set of core engineering playbooks (`bug-fix`, `feature`, `refactor`, `perf`) as built-in `SKILL.md` skills in `kohaku/skills/`.
  - *Laziness Protocol* (minimal diffs) and *Prove It Works* (evidence-backed completion) as crisp review criteria in `review_work`.
  - Turning recurring mistakes into programmatic checks (ruff/tests/scripts) rather than growing prompt prose.
- **Don't blindly copy:**
  - Heavy 23-playbook taxonomies upfront—start with 3–5 high-value playbooks and validate whether agents follow them reliably.
  - Rigid verbatim step locking for trivial one-line edits (keep small tasks fast and direct).

---

## 2. `billion-context` / `bili` (`ranxianglei/billion-context`)

- **Origin:** Open-source context-compression proxy and plugin ecosystem (`ranxianglei/billion-context`, plus `ranxianglei/billion-context-pi` for Pi ACP).
- **Problem it solves:** Long-running coding sessions (days/weeks) bloat conversation history, causing runaway token spend, slow turns, quality degradation, and destructive one-way auto-compaction that throws away exact details the model later needs.
- **Mental model:** **Active Context Pruning (ACP)**—replace blind truncation / monolithic background summarization with **model-driven, reversible, searchable, multi-tier folding**.

### How It Actually Works

1. **Architecture:**
   - Runs as a local proxy between the coding agent and provider APIs (supporting Anthropic, OpenAI, and Gemini wire formats), or as an in-process plugin (Pi, OpenCode, `bili omp` for Oh-My-Pi).
   - Intercepts the message stream and dynamically injects context-management tools directly to the model.

2. **The 4 core model-facing tools:**
   - **`compress`**: The *model itself* decides when and which message range to fold into a structured, high-fidelity summary block.
   - **`decompress`**: On-demand restoration of a specific folded block when the model realizes it needs exact historical lines, snippets, or error messages.
   - **`search_context`**: Keyword search directly across compressed summaries *and* hidden original history without unpacking whole blocks.
   - **`acp_status`**: Shows current context usage and which ranges are eligible for compression.

3. **Multi-tier hierarchical summaries:**
   - Folded spans scale progressively across tiers (e.g., **Capture → Distill → Condense** / Tier 1 → Tier 2 → Tier 3).
   - Older summaries get distilled further while recent turns stay uncompressed, letting a single session process massive cumulative token volume while keeping active context lean (~150K–200K tokens).

4. **Selective protection & retention:**
   - User messages, critical system prompts/rules, and the immediate working set are protected from accidental folding.
   - Opt-in mechanisms (`acp_rule`, tool-result `absorb`) keep vital ongoing task lists and core rules alive across folds.

5. **Prefix-cache preservation:**
   - Because summaries are written in **small, incremental ranges** rather than rewriting the entire prompt history at once, the static prefix stays intact—reported to keep prefix-cache hit rates around **95–97%**.

### Key Lessons for Kohaku

- **What Kohaku already does well** (`kohaku/context/compaction.py`, `kohaku/session/source_compaction.py`, `kohaku/context/tool_result_gate.py`):
  - **Lossless canonical store:** Compaction does not delete raw messages on disk (`SourceSnapshot` stays intact); it only builds a request projection.
  - **Oversized tool-output persistence:** `ToolResultGate` already persists tool outputs > 16K chars and replaces them with a head/tail preview + `read_artifact(reference=...)`.
  - **User pinning & dependency gating:** Newest user message is pinned (`pinned_event_id`), and checkpoints with artifact references require `_has_active_retrieval_schema`.
- **Where Kohaku still falls short (and `billion-context` genuinely helps):**
  1. **No retrieval over compacted history (highest-value win):** Even though `SourceSnapshot` is lossless on disk, the model has no `search_context` / `decompress` tool to inspect verbatim turns that were folded into the `CheckpointNode`. Adding read-only history search + span retrieval directly reduces post-compaction hallucination with zero cache risk.
  2. **Single monolithic `CheckpointNode`:** `source_compaction.py` enforces at most one `CheckpointNode` for the entire prefix. Every compaction rewrites from the front (invalidating the whole history prefix cache) and risks summary-of-summary drift. Moving to **append-only / tiered summary blocks** preserves the front prefix cache and reduces drift.
- **Caveats — don't blindly copy:**
  - **No external HTTP proxy:** Kohaku owns `CompactionEngine`; keep it in-process.
  - **Caution on pure model-driven `compress`:** Asking the model to decide when to compress adds tool-call overhead and risks either premature compression (causing hallucination) or never compressing. Keep the engine as the safety net, add **search + decompress** first, and treat model-initiated span folding as an opt-in experiment for very long sessions.

---

## 3. `oh-my-pi` / `omp` (`can1357/oh-my-pi`)

- **Origin:** Open-source "batteries-included" terminal coding agent harness (fork of Mario Zechner's minimalist `pi` agent, created by Can Bölük / Stencil Labs).
- **Problem it solves:** Single-model, minimal-tool agents waste frontier-model tokens on trivial chores (commit messages, titles, broad searches) and lack deep IDE-grade primitives (LSP, DAP, tree-sitter) or independent oversight.
- **Mental model:** Turn the terminal into an IDE-grade agent runtime with **declarative `modelRoles`**, parallel subagent management, and an independent `advisor` watcher.

### How It Actually Works

1. **`modelRoles` matrix (`~/.omp/agent/config.yml`):**
   - Declaratively maps operational duties to `provider/model:thinking_effort` pairs:
     - `default` — primary session driver.
     - `plan` — reasoning-heavy model for architecture/plan mode.
     - `slow` — deep-reasoning model for hard debugging or intricate reviews.
     - `task` — model for delegated parallel subagents / worker threads.
     - `smol` / `tiny` — fast, cheap model for low-complexity chores (file titles, triage).
     - `commit` — lightweight model for commit messages.
     - `advisor` — **independent oversight model** that monitors turns on its own context window and chimes in with warnings, security concerns, or alternative approaches without executing code directly.

2. **Subagent pinning & Agent Hub:**
   - Custom agents under `.omp/agents/*.md` can pin a `model:` directly in YAML frontmatter—no code changes needed.
   - Pressing `Alt+A` opens the **Agent Hub** TUI roster showing live activity and resource usage per subagent, supporting transcript inspection, steering, reviving parked agents, and killing stuck tasks.

3. **IDE-grade built-in tooling:**
   - LSP clients (symbol-aware refactoring), DAP support (driving debuggers like `lldb`/`dlv`), tree-sitter structural parsing, fast ripgrep search, browser, and persistent Python/Bun runtimes.

### Key Lessons for Kohaku

- **Borrow:**
  - Role-based model + thinking-effort mapping (`model_presets` + `superagent.model_routing` in Kohaku already mirror `modelRoles`—adding explicit `explorer` / `reviewer` / `smol` role defaults completes the picture).
  - Keeping the `advisor` / `review_work` role on an **independent context window** so oversight never bloats the main session.
  - Per-role frontmatter model pinning (for skills/subagents when appropriate).
  - Thinking-effort as a first-class part of role configuration (e.g., high/xhigh for planning, low/none for quick read-only scans).
- **Don't blindly copy:**
  - Heavy TUI-only complexity (`Agent Hub`) when Kohaku already has Desktop/WebUI/Mobile session UIs.
  - Turning every read into a delegated role—remember `@jz3654`'s warning against human org-chart over-engineering.

---

## 4. How All Three Fit Together for Kohaku

| Layer | Reference | Core Mechanism | Kohaku Surface |
| --- | --- | --- | --- |
| **Model & Role Routing** | `oh-my-pi` (`modelRoles`) | Map duties (`explorer`, `review`, `plan`, `smol`) to model + effort; keep `advisor`/review isolated | `kohaku/config/schema.py`, `kohaku/agent/delegation.py` |
| **Context Longevity** | `billion-context` (`bili`) | Model-driven, reversible, searchable, multi-tier range folding that preserves prefix caching | `kohaku/context/compaction.py`, `kohaku/context/budget.py` |
| **Engineering Rigor** | `pstack` (`/poteto-mode`) | Goal + pass-condition routing, concise playbooks, *Laziness Protocol*, *Prove It Works*, lint-over-prompts | `kohaku/skills/`, `kohaku/agent/tools/plan.py`, `review_work` |

Together, they reinforce the exact thesis of our [hybrid cloud + local cooperation](hybrid-cloud-local-cooperation.md) research:
1. Keep the **main frontier cloud model** focused on reasoning, planning, and implementation with a **clean, high-cache-hit context**.
2. Use **cheap/local models** as high-concurrency, read-only helpers (`explore`, triage, summaries)—not implementers.
3. Keep **review isolated** (`review_work` / `advisor`).
4. Make **compaction reversible and incremental** instead of one-way lossy rewrites.
5. Enforce **engineering rigor via small playbooks and deterministic lints**, not bloated prompts.

---

## 5. Skills vs. Architecture: What Belongs Where in Kohaku?

In Kohaku, skills (`kohaku/agent/skills.py` + `kohaku/skills/*/SKILL.md`) are **pure Markdown instructions** loaded in one of three modes: `always: true` (every turn), `$skill-name` (turn-only explicit), or on-demand via `skills_summary` + `read_file`. They **cannot** register Python tools, mutate message history, manage prefix-cache boundaries, or configure concurrency/fallbacks.

Therefore, **no major architectural rewrite is needed**, but we should **split** the learnings cleanly:

| Capability | Where it belongs | Default-on? | Why |
| --- | --- | --- | --- |
| **Engineering playbooks** (`bug-fix`, `feature`, `refactor`, *Laziness Protocol*, *Prove It Works*) | **Skills** (`kohaku/skills/`) | **On-demand / `$skill`** (not `always: true`) | Pure workflow discipline. Making full playbooks `always: true` would bloat system prompts on simple tasks and hurt context cleanliness. |
| **Offload & isolated-review guidance** (when to call `explore` vs. direct read, when to call `review_work`) | **Lightweight skill or tool descriptions** | **Light default** (short tool descriptions) | Models already see `explore` / `review_work` descriptions; keep guidance brief so the model decides organically. |
| **Role-to-preset routing** (`explorer`, `reviewer`, `smol`), `max_parallel_explore_agents`, local fallback, grounded `run_explore` contract | **Small runtime/config change** (`schema.py`, `delegation.py`) | **Config-driven** | Skills cannot bind presets, raise semaphore limits, or handle offline local endpoints. |
| **Reversible, searchable compaction** (`compress`, `decompress`, `search_context`, `status`, incremental range folding) | **Runtime change** (`kohaku/context/compaction.py`, `budget.py`) | **Runtime feature** (opt-in → default after eval) | Must own canonical transcript storage, tool registration, and prefix-cache preservation (`PromptUsageAnchor`). |
| **Lint-as-context-hygiene** (preventing repeated mistakes) | **Deterministic project checks** (`ruff`, tests, scripts) | **Repo-level** | Advisory prose in skills gets forgotten; programmatic checks catch errors with zero prompt bloat. |

---

## 6. Architectural Comparison: `pstack` Harness Patterns vs. Kohaku Core Modules

Four areas in `pstack` overlap with Kohaku's own runtime rather than belonging in new standalone skills. Comparing them highlights targeted architectural lessons for Kohaku:

| `pstack` Pattern | Kohaku Counterpart | What Kohaku Already Does Well | Concrete Architectural Lesson for Kohaku |
| --- | --- | --- | --- |
| **`swarm`** (parallel slice fan-out + independent multi-model verifiers) | `delegation.py` (`explore`, `review_work`, `delegate_task`), `spawn.py` | Bounded `write_scope` isolation on workers; semaphore-gated `explore` | Support clean parallel fan-out for read-only `explore` and independent `review_work` verifiers (currently `_ForegroundTool.supports_parallel_calls` is `False` and `max_parallel_explore_agents` defaults to `2`) with structured aggregation. |
| **`session-pickup`** (reconstruct in-flight branch + prior transcript + decision log) | `session/`, `goal_state.py`, `plan.py` | Persists canonical `SourceSnapshot` and live `update_plan` state within a session | Add a general **cross-session handoff / pickup** path when starting a fresh session on an existing project/task (combining prior `plan`/`goal_state`, key decisions from `SourceSnapshot`, and `git status/diff` when in a git repo). |
| **`autopilot-stack` / `orchestrate`** (stacked PR queue; coordinator owns topology; stop short of merge) | SuperAgent + Kohaku Board (`docs/architecture/superagent.md`, `board.md`), Permission model | Explicit `write_scope`, `background=True`, `followup_child`, Board tracking, approval gates | Do **not** hardcode git-merge logic into the general harness. Keep the core harness rule general (**human approval gate before irreversible / externally visible final actions**, via Kohaku's permission/approval model) and keep git-specific merge-gate rules inside the coding skill (`shipping.md`). |
| **`authoring-a-skill` / `automate-me`** (mine recurring habits into skills or lints) | `kohaku/skills/skill-creator/SKILL.md` | Already enforces conciseness, degrees of freedom, and progressive disclosure (`scripts/`, `references/`, `assets/`) | Enrich `skill-creator` with two short gates: (1) *"Should this recurring mistake be a lint/test instead of a skill?"* and (2) *"Does the YAML `description` have sharp `Use when...` trigger criteria?"* |


