Status: in-progress
Area: context, sessions, agent
Updated: 2027-01-02

# Context Compaction Improvements (Reversible & Cache-Friendly Folding)

Improvement plan for `kohaku/context/` and `kohaku/session/`, informed by our study of `billion-context` (`acp-kernel`) in [open-source-agent-skills-study.md](open-source-agent-skills-study.md).

## Problem Statement

Kohaku already persists a lossless canonical transcript (`SourceSnapshot` in `kohaku/session/source_compaction.py`), pins the newest user message (`pinned_event_id`), persists oversized tool outputs via `ToolResultGate` (`kohaku/context/tool_result_gate.py`), and tracks incremental prompt usage via `PromptUsageAnchor` (`kohaku/context/budget.py`).

However, two gaps remain in long sessions:

1. **One-way visibility after compaction:** Once turns are folded into a `CheckpointNode`, the model has no tool to search or pull back verbatim earlier turns from `SourceSnapshot`. Guessing from a summary causes post-compaction hallucination.
2. **Single monolithic `CheckpointNode`:** `source_compaction.py` enforces at most one `CheckpointNode` (`expected = (previous_checkpoint,)`). Every compaction (default `pressure_trigger_ratio = 0.80` → `target_ratio = 0.50`) rewrites the prefix from the start, invalidating the full history prefix cache and compounding summary-of-a-summary drift.

## Non-Goals

- No external HTTP proxy layer (keep everything in-process inside `CompactionEngine`).
- Do not remove engine-enforced safety compaction—models can forget to compress.
- Do not force aggressive compaction on small sessions or large-window models before needed.

## Phased Plan

### Phase 1: Searchable & Reversible Compacted History (Priority 1 — Implemented)
Expose read-only retrieval over compacted canonical turns stored in `SourceSnapshot`:

- **Implemented:**
  - `kohaku/session/history_retrieval.py`: read-only canonical (`SourceSnapshot`) + legacy (`Session`) history extraction, root-visibility filtering, `compacted` status tagging, ranked substring/multi-term search, and bounded verbatim span retrieval.
  - `kohaku/agent/tools/session_history.py`: auto-discovered deferred, read-only, concurrency-safe tools (`search_session_history`, `read_history_span`) scoped strictly to the active session.
  - `kohaku/templates/TOOLS.md`: usage guidance documenting compacted turn retrieval via `tool_search`.
  - `tests/agent/tools/test_session_history.py`: unit and isolation tests covering canonical compaction, legacy fallback, truncation bounds, and error handling.

### Phase 2: Append-Only / Tiered Checkpoint Blocks (Priority 2 — Implemented)
Preserve immutable older summary segments at the front of `CheckpointNode.summary` while keeping all A3 single-checkpoint persistence invariants (`schema_version` 1/2, `prefix_digest`, `SummaryDependencyProof`) intact:

- **Implemented:**
  - `kohaku/session/summary.py`: added `has_canonical_summary_headings`, `split_summary_segments`, `count_summary_segments`, `can_append_summary_segment`, `append_summary_segment`, and `compaction_summary_prompt(append_delta=...)`. Guarantees byte-identical rendered `conversation_summary_block(...)` prefixes across Tier-1 updates before triggering a Tier-2 full rollup.
  - `kohaku/config/schema.py` + `context_governance.py` + `runner.py` + `loop.py`: added `SourceCompactionConfig.max_append_segments` (`maxAppendSegments`, default `3`, range `1..8`; `1` forces full rollup every compaction).
  - `kohaku/context/compaction.py` + `kohaku/agent/memory.py` + `kohaku/context/compaction_flatten.py`: wired append-only delta mode across Mode 1 prefix, Mode 0 canonical, and Mode 2 flattened compaction with automatic budget/size fallback to full rollup.
  - `tests/context/test_append_only_compaction.py`: verifies byte-identical prefix preservation, multi-compaction Tier-1 append → Tier-2 rollup lifecycle, and `max_append_segments=1` rollup override.

### Phase 3: Large-Window Tuning & Optional Model-Initiated Folding (Experimental)
- Benchmark `pressure_trigger_ratio` / `target_ratio` on large-context cloud models (e.g., 400K–1M windows) to verify we aren't compacting too early or discarding too much (`target_ratio = 0.50` may be overly aggressive on huge windows).
- Optionally evaluate a lightweight `fold_completed_span` tool for multi-hour sessions—only promote if benchmarks show net gains in accuracy and cache hit rate over Phase 1 + Phase 2.

## Verification & Metrics

Before promoting Phase 2 or Phase 3 to default behavior, compare against current `CompactionEngine` on long multi-turn coding sessions:
- Post-compaction recall accuracy (exact flags, error strings, earlier decisions).
- Provider prompt-cache hit rate across compactions.
- Total input/cached/output tokens and wall-clock latency.
- Existing compaction & projection test suite (`tests/` under `context/` and `session/`).
