# Playbook: Prototype

Use when an approach carries real technical uncertainty and a fast throwaway spike is cheaper than designing production code blind.

Copy these steps into your active task checklist.

## Steps

1. **Name the single risky assumption to test.**
   - Define the exact pass/fail signal that proves or disproves the idea before writing any code.
2. **Isolate the spike.**
   - Put throwaway code in a scratch path, temporary script, or isolated branch—never mix unverified spike code into production modules.
3. **Build the thinnest runnable slice.**
   - Skip polish, config plumbing, and edge-case scaffolding; test only the core mechanism.
4. **Run it and record observed facts.**
   - Capture real outputs, failure modes, latency, or constraints learned from executing the spike.
5. **Decide and clean up.**
   - Record the verdict (proceed, pivot, or drop) and delete throwaway spike artifacts before switching to `feature.md` for clean production implementation.
