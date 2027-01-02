# Kohaku Skills

This directory contains built-in skills that extend Kohaku's capabilities.

## Skill Format

Each skill is a directory containing a `SKILL.md` file with:
- YAML frontmatter (name, description, metadata)
- Markdown instructions for the agent

When skills reference large local documentation or logs, prefer Kohaku's built-in
`grep` tool to narrow the search space before loading full files.
Use `grep(output_mode="count")` / `files_with_matches` for broad searches first,
use `head_limit` / `offset` to page through large result sets,
and `grep(glob="*.md")` to filter by file name pattern.

## Attribution

These skills are adapted from [OpenClaw](https://github.com/openclaw/openclaw)'s skill system.
The skill format and metadata structure follow OpenClaw's conventions to maintain compatibility.

## Available Skills

| Skill | Description |
|-------|-------------|
| `github` | Interact with GitHub using the `gh` CLI |
| `weather` | Get weather info using wttr.in and Open-Meteo |
| `video-understanding` | Extract timestamped key frames from local videos before analysis or editing |
| `tmux` | Remote-control tmux sessions |
| `webapp-testing` | Test web apps in a visible browser, including desktop/mobile UI checks |
| `mobile-app-testing` | Drive local iOS simulators and Android emulators with agent_device |
| `mobile-dogfood` | Explore a mobile app on local emulators/simulators and capture evidence |
| `engineering-mode` | Verification-first workflow router and playbooks for bug fixes, features, refactors, investigations, shipping, evals, and prototypes |
| `verify-and-unslop` | Standalone TDD, proof-backed verification, adversarial review, and diff-cleanup skill |
| `skill-creator` | Create new skills |
