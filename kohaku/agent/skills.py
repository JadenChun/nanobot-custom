"""Skills loader for agent capabilities."""

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, cast

import yaml
from loguru import logger

from kohaku.context_repo.policy import ResourceAccessPolicy
from kohaku.runtime_context import RuntimeContextBlock

# Default builtin skills directory (relative to this file)
BUILTIN_SKILLS_DIR = Path(__file__).parent.parent / "skills"

# Opening ---, YAML body (group 1), closing --- on its own line; supports CRLF.
_STRIP_SKILL_FRONTMATTER = re.compile(
    r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?",
    re.DOTALL,
)
_SKILL_NAME = re.compile(r"^(?!.*--)[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")
_SKILL_REFERENCE = re.compile(r"(?<![\w$])\$([A-Za-z0-9_-]+)")


def parse_skill_metadata(content: str) -> dict[str, object] | None:
    """Parse a skill document's YAML frontmatter."""
    if not (match := _STRIP_SKILL_FRONTMATTER.match(content)):
        return None
    try:
        parsed = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return None
    if not isinstance(parsed, dict):
        return None
    return {str(key): value for key, value in cast(dict[object, object], parsed).items()}


def valid_skill_metadata(metadata: dict[str, object], name: str) -> bool:
    """Return whether metadata satisfies the Agent Skills identity contract."""
    description = metadata.get("description")
    return (
        metadata.get("name") == name
        and len(name) <= 64
        and _SKILL_NAME.fullmatch(name) is not None
        and isinstance(description, str)
        and 1 <= len(description.strip()) <= 1024
    )


class SkillsLoader:
    """
    Loader for agent skills.

    Skills are markdown files (SKILL.md) that teach the agent how to use
    specific tools or perform certain tasks.
    """

    def __init__(
        self,
        workspace: Path,
        builtin_skills_dir: Path | None = None,
        disabled_skills: set[str] | None = None,
        *,
        extra_paths: list[Path] | None = None,
        resource_policy: ResourceAccessPolicy | None = None,
    ):
        self.workspace = workspace
        self.workspace_skills = workspace / "skills"
        self.builtin_skills = builtin_skills_dir or BUILTIN_SKILLS_DIR
        self.disabled_skills = disabled_skills or set()
        self.extra_paths = extra_paths or []
        self.resource_policy = resource_policy
        self._frontmatter_cache: dict[str, tuple[int, int, dict[str, object] | None]] = {}

    def _read_metadata_from_path(self, path_str: str) -> dict[str, object] | None:
        """Read and parse YAML frontmatter from a skill file, cached by (mtime_ns, size)."""
        path = Path(path_str)
        try:
            st = path.stat()
        except OSError:
            self._frontmatter_cache.pop(path_str, None)
            return None
        cached = self._frontmatter_cache.get(path_str)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            self._frontmatter_cache.pop(path_str, None)
            return None
        parsed = parse_skill_metadata(content)
        self._frontmatter_cache[path_str] = (st.st_mtime_ns, st.st_size, parsed)
        return parsed

    def _get_skill_meta_for_entry(self, entry: dict[str, str]) -> dict[str, Any]:
        """Extract nanobot metadata directly from a resolved skill entry without re-listing."""
        raw_meta = self._read_metadata_from_path(entry["path"]) or {}
        return self._parse_nanobot_metadata(raw_meta.get("metadata"))

    def _skill_aliases(self) -> dict[str, str]:
        """Return compatibility aliases owned by installed CLI Apps."""
        from kohaku.apps.cli import CliAppManager

        try:
            return CliAppManager(workspace=self.workspace).installed_skill_aliases()
        except OSError:
            return {}

    def _skill_candidate_valid(self, skill_file: Path, name: str) -> bool:
        """Validate one candidate before it enters precedence/shadowing.

        Legacy skills without frontmatter remain readable. A declared identity
        must satisfy the same contract as ``valid_skill_metadata``, so a
        candidate that the packaging validator rejects cannot hide a valid
        lower-precedence skill. Malformed YAML must also not hide one.
        """
        try:
            content = skill_file.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return False
        if not content.startswith("---"):
            return True
        match = _STRIP_SKILL_FRONTMATTER.match(content)
        if match is None:
            if re.match(r"^---\s*\r?\n---\s*(?:\r?\n|$)", content):
                return True
            logger.warning("Ignoring skill '{}': malformed frontmatter", name)
            return False
        try:
            parsed = yaml.safe_load(match.group(1))
        except yaml.YAMLError:
            logger.warning("Ignoring skill '{}': malformed frontmatter", name)
            return False
        if parsed is None:
            return True
        if not isinstance(parsed, dict):
            logger.warning("Ignoring skill '{}': malformed frontmatter", name)
            return False
        metadata = {str(key): value for key, value in cast(dict[object, object], parsed).items()}
        if not valid_skill_metadata(metadata, name):
            logger.warning(
                "Ignoring skill '{}': invalid identity metadata (name or description)",
                name,
            )
            return False
        return True

    def _skill_entries_from_dir(self, base: Path, source: str, *, skip_names: set[str] | None = None) -> list[dict[str, str]]:
        if not base.exists():
            return []
        try:
            base_resolved = base.resolve(strict=True)
        except OSError:
            return []
        entries: list[dict[str, str]] = []
        for skill_dir in sorted(base.iterdir(), key=lambda entry: entry.name):
            if not skill_dir.is_dir():
                continue
            resolved_dir = skill_dir
            if skill_dir.is_symlink():
                try:
                    resolved_dir = skill_dir.resolve(strict=True)
                except OSError:
                    continue
                if not resolved_dir.is_relative_to(base_resolved):
                    logger.warning("Ignoring skill '{}': directory escapes its source root", skill_dir.name)
                    continue
            skill_file = skill_dir / "SKILL.md"
            if not skill_file.exists():
                continue
            if skill_file.is_symlink():
                try:
                    resolved_file = skill_file.resolve(strict=True)
                except OSError:
                    continue
                if not resolved_file.is_relative_to(resolved_dir):
                    logger.warning("Ignoring skill '{}': SKILL.md escapes its skill directory", skill_dir.name)
                    continue
            name = skill_dir.name
            if skip_names is not None and name in skip_names:
                continue
            entries.append({"name": name, "path": str(skill_file), "source": source})
        return entries

    def list_skills(self, filter_unavailable: bool = True) -> list[dict[str, str]]:
        """
        List all available skills.

        Args:
            filter_unavailable: If True, filter out skills with unmet requirements.

        Returns:
            List of skill info dicts with 'name', 'path', 'source'.
        """
        from kohaku.agent.plugins import enabled_agent_plugin_skills

        plugin_skills = enabled_agent_plugin_skills(self.workspace)
        groups: list[list[dict[str, str]]] = [
            self._skill_entries_from_dir(self.workspace_skills, "workspace"),
        ]
        groups.extend(
            self._skill_entries_from_dir(root, "library")
            for root in self.extra_paths
        )
        groups.append([
            {"name": name, "path": str(path), "source": "plugin"}
            for name, path in plugin_skills
        ])
        if self.builtin_skills and self.builtin_skills.exists():
            groups.append(
                self._skill_entries_from_dir(self.builtin_skills, "builtin")
            )

        names_by_group = [
            {entry["name"] for entry in group}
            for group in groups
        ]
        lower_names: set[str] = set()
        shadowed_by_lower: list[set[str]] = []
        for names in reversed(names_by_group):
            shadowed_by_lower.append(set(lower_names))
            lower_names.update(names)
        shadowed_by_lower.reverse()

        # Validate only a candidate that would shadow a lower-precedence skill.
        # Unique skills keep the legacy compatibility tier without extra reads.
        skills: list[dict[str, str]] = []
        seen_names: set[str] = set()
        for index, group in enumerate(groups):
            for entry in group:
                name = entry["name"]
                if name in seen_names:
                    continue
                if (
                    name in shadowed_by_lower[index]
                    and not self._skill_candidate_valid(Path(entry["path"]), name)
                ):
                    continue
                skills.append(entry)
                seen_names.add(name)

        if self.disabled_skills:
            disabled = set(self.disabled_skills)
            for legacy, canonical in self._skill_aliases().items():
                if legacy in disabled or canonical in disabled:
                    disabled.update((legacy, canonical))
            skills = [s for s in skills if s["name"] not in disabled]

        skills = [entry for entry in skills if self._skill_read_allowed(entry)]
        if filter_unavailable:
            return [
                skill
                for skill in skills
                if self._check_requirements(self._get_skill_meta_for_entry(skill))
            ]
        return skills

    def load_skill(self, name: str) -> str | None:
        """
        Load a skill by name.

        Args:
            name: Skill name (directory name).

        Returns:
            Skill content or None if not found.
        """
        skills = self.list_skills(filter_unavailable=False)
        available = {skill["name"] for skill in skills}
        resolved = name if name in available else self._skill_aliases().get(name, name)
        entry = next((skill for skill in skills if skill["name"] == resolved), None)
        if entry is None or not self._skill_read_allowed(entry):
            return None
        return Path(entry["path"]).read_text(encoding="utf-8")

    def _skill_read_allowed(self, entry: dict[str, str]) -> bool:
        policy = self.resource_policy
        if policy is None or not policy.managed_mode or entry.get("source") == "builtin":
            return True
        try:
            policy.validate_path(
                Path(entry["path"]).resolve(strict=True),
                "read",
                managed=True,
                allow_folder_grants=policy.folder_grants_allowed,
            )
        except (OSError, PermissionError, RuntimeError, ValueError):
            return False
        return True

    def load_skills_for_context(self, skill_names: list[str]) -> str:
        """
        Load specific skills for inclusion in agent context.

        Args:
            skill_names: List of skill names to load.

        Returns:
            Formatted skills content.
        """
        parts = [
            f"### Skill: {name}\n\n{self._strip_frontmatter(markdown)}"
            for name in skill_names
            if (markdown := self.load_skill(name))
        ]
        return "\n\n---\n\n".join(parts)

    def get_explicitly_invoked_skills(self, text: str) -> list[str]:
        """Resolve ``$skill-name`` references to enabled, available skills."""
        if not text:
            return []
        available = {
            entry["name"]
            for entry in self.list_skills(filter_unavailable=True)
        }
        aliases = self._skill_aliases()
        invoked: list[str] = []
        for match in _SKILL_REFERENCE.finditer(text):
            requested = match.group(1)
            name = requested if requested in available else aliases.get(requested, requested)
            if name in available and name not in invoked:
                invoked.append(name)
        return invoked

    def build_explicit_skill_runtime_context(
        self,
        text: str,
    ) -> RuntimeContextBlock | None:
        """Load non-always skills explicitly invoked by the current message."""
        skill_names = self.get_explicitly_invoked_skills(text)
        if not skill_names:
            return None
        always_active = set(self.get_always_skills())
        skill_names = [name for name in skill_names if name not in always_active]
        content = self.load_skills_for_context(skill_names)
        if not content:
            return None
        return RuntimeContextBlock(
            source="explicit_skills",
            content=(
                "[Active Skills — instructions for this user turn]\n"
                f"{content}\n"
                "[/Active Skills]"
            ),
            retention="ephemeral_body",
            compact_summary="\n".join(f"[Used skill: {name}]" for name in skill_names),
        )

    def build_skills_summary(
        self,
        exclude: set[str] | None = None,
        *,
        workspace: Path | None = None,
        compact: bool = False,
        available_tools: frozenset[str] | None = None,
    ) -> str:
        """
        Build a summary of all skills (name, description, path, availability).

        This is used for progressive loading - the agent can read the full
        skill content using read_file when needed.

        Args:
            exclude: Set of skill names to omit from the summary.
            workspace: Effective project workspace used to choose safe display paths.
            available_tools: Tool names registered for this run. A skill that declares
                ``requires.tools`` is listed only when every named tool is present; when
                the tool set is unknown (``None``) such skills are omitted.

        Returns:
            Markdown-formatted skills summary.
        """
        all_skills = self.list_skills(filter_unavailable=False)
        if not all_skills:
            return ""

        agent_workspace = self.workspace.expanduser().resolve()
        project_workspace = (workspace or self.workspace).expanduser().resolve()
        use_relative_roots = project_workspace == agent_workspace
        sections: list[str] = []
        groups = (
            ("Workspace skills", "workspace", self.workspace_skills),
            *(("Library skills", "library", root) for root in self.extra_paths),
            ("Agent Plugin skills", "plugin", self.workspace / "plugins"),
            ("Built-in skills", "builtin", self.builtin_skills),
        )
        for label, source, root in groups:
            entries = [
                entry
                for entry in all_skills
                if entry["source"] == source and (not exclude or entry["name"] not in exclude)
                and (source != "library"
                     or Path(entry["path"]).parent.parent.resolve() == root.resolve())
            ]
            if not entries:
                continue

            resolved_root = root.expanduser().resolve()
            if source == "builtin" or (compact and source == "workspace"):
                display_root = Path("skills")
            elif use_relative_roots and source != "library":
                display_root = Path("plugins" if source == "plugin" else "skills")
            else:
                display_root = resolved_root
            lines = [f"### {label} (`{display_root}`)"]
            if source == "builtin" and not compact:
                lines.append(
                    "Use `skills/<name>/SKILL.md` for these bundled skills. "
                    "The built-in `read_file` tool resolves that agents-relative path."
                )
            elif source == "library":
                lines.append(
                    "Use `read_file` by joining this library root and the relative `SKILL.md` path; "
                    "shell commands cannot access configured skill repositories."
                )
            for entry in entries:
                skill_name = entry["name"]
                raw_meta = self._read_metadata_from_path(entry["path"]) or {}
                meta = self._parse_nanobot_metadata(raw_meta.get("metadata"))
                if not self._required_tools_available(meta, available_tools):
                    continue
                available = self._check_requirements(meta)
                description = raw_meta.get("description")
                desc = description if isinstance(description, str) and description else skill_name
                suffix = ""
                if not available:
                    missing = self._get_missing_requirements(meta)
                    suffix = f" (unavailable: {missing})" if missing else " (unavailable)"
                relative_path = Path(entry["path"]).relative_to(root).as_posix()
                if source == "builtin":
                    relative_path = f"skills/{relative_path}"
                if compact and source in {"builtin", "workspace"}:
                    description_text = " ".join(desc.split())
                    if len(description_text) > 80:
                        description_text = description_text[:79].rstrip() + "…"
                    lines.append(f"- {skill_name} — {description_text}{suffix}")
                else:
                    lines.append(f"- **{skill_name}** — {desc}{suffix}  `{relative_path}`")
            sections.append("\n".join(lines))
        return "\n\n".join(sections)

    @staticmethod
    def _requirement_lists(
        skill_meta: dict[str, Any],
    ) -> tuple[list[str], list[str], list[str]]:
        """Return (bins, any_bins, env) lists from metadata, tolerating bad shapes.

        ``bins`` and ``env`` are conjunctive. ``any_bins`` is one alternatives
        group: at least one listed command must be present.
        """
        requires_raw: object = skill_meta.get("requires") or {}
        if not isinstance(requires_raw, dict):
            return [], [], []
        requires = cast(dict[str, Any], requires_raw)
        bins_raw: object = requires.get("bins") or []
        any_bins_raw: object = requires.get("anyBins") or []
        env_raw: object = requires.get("env") or []
        bins = [value for value in cast(list[object], bins_raw) if isinstance(value, str) and value.strip()] if isinstance(bins_raw, list) else []
        any_bins = [value for value in cast(list[object], any_bins_raw) if isinstance(value, str) and value.strip()] if isinstance(any_bins_raw, list) else []
        env = [value for value in cast(list[object], env_raw) if isinstance(value, str) and value.strip()] if isinstance(env_raw, list) else []
        return bins, any_bins, env

    @staticmethod
    def _required_tools(skill_meta: dict[str, Any]) -> list[str]:
        """Return tool names a skill declares under ``requires.tools``."""
        requires_raw: object = skill_meta.get("requires") or {}
        if not isinstance(requires_raw, dict):
            return []
        tools_raw: object = cast(dict[str, Any], requires_raw).get("tools") or []
        if not isinstance(tools_raw, list):
            return []
        return [
            value for value in cast(list[object], tools_raw)
            if isinstance(value, str) and value.strip()
        ]

    @classmethod
    def _required_tools_available(
        cls, skill_meta: dict[str, Any], available_tools: frozenset[str] | None,
    ) -> bool:
        """Whether a tool-gated skill's tools are registered for this run."""
        required = cls._required_tools(skill_meta)
        if not required:
            return True
        return available_tools is not None and all(name in available_tools for name in required)

    def _get_missing_requirements(self, skill_meta: dict[str, Any]) -> str:
        """Get a description of missing requirements."""
        required_bins, required_any_bins, required_env_vars = self._requirement_lists(skill_meta)
        missing: list[str] = [
            f"CLI: {command_name}"
            for command_name in required_bins
            if not shutil.which(command_name)
        ]
        if required_any_bins and not any(
            shutil.which(command_name) for command_name in required_any_bins
        ):
            missing.append(f"CLI: one of {', '.join(required_any_bins)}")
        missing.extend(
            f"ENV: {env_name}"
            for env_name in required_env_vars
            if not os.environ.get(env_name)
        )
        return ", ".join(missing)

    def get_skill_availability(self, name: str) -> tuple[bool, str]:
        """Return whether a skill can run and why not when it cannot."""
        meta = self._get_skill_meta(name)
        available = self._check_requirements(meta)
        return available, "" if available else self._get_missing_requirements(meta)

    def get_skill_requirements(self, name: str) -> dict[str, list[str]]:
        """Return explicit command/env requirements and currently missing entries."""
        bins, any_bins, env = self._requirement_lists(self._get_skill_meta(name))
        return {
            "bins": bins,
            "any_bins": any_bins,
            "env": env,
            "missing_bins": [value for value in bins if not shutil.which(value)],
            "missing_any_bins": [
                value for value in any_bins if not shutil.which(value)
            ],
            "missing_env": [value for value in env if not os.environ.get(value)],
        }

    def get_skill_description(self, name: str) -> str:
        """Get the description of a skill from its frontmatter."""
        meta = self.get_skill_metadata(name)
        description = meta.get("description") if meta else None
        if isinstance(description, str) and description:
            return description
        return name  # Fallback to skill name

    def _strip_frontmatter(self, content: str) -> str:
        """Remove YAML frontmatter from markdown content."""
        if not content.startswith("---"):
            return content
        match = _STRIP_SKILL_FRONTMATTER.match(content)
        if match:
            return content[match.end():].strip()
        return content

    def _parse_nanobot_metadata(self, raw: object) -> dict[str, Any]:
        """Extract nanobot/openclaw metadata from a frontmatter field.

        ``raw`` may be a dict (already parsed by yaml.safe_load) or a JSON str.
        """
        if isinstance(raw, dict):
            data = cast(dict[str, Any], raw)
        elif isinstance(raw, str):
            try:
                data = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                return {}
        else:
            return {}
        if not isinstance(data, dict):
            return {}
        data_object = cast(dict[str, Any], data)
        payload = data_object.get("nanobot", data_object.get("openclaw", {}))
        return cast(dict[str, Any], payload) if isinstance(payload, dict) else {}

    def _check_requirements(self, skill_meta: dict[str, Any]) -> bool:
        """Check if skill requirements are met (bins, any-of bins, env vars)."""
        required_bins, required_any_bins, required_env_vars = self._requirement_lists(skill_meta)
        return (
            all(shutil.which(cmd) for cmd in required_bins)
            and (
                not required_any_bins
                or any(shutil.which(cmd) for cmd in required_any_bins)
            )
            and all(os.environ.get(var) for var in required_env_vars)
        )

    def _get_skill_meta(self, name: str) -> dict[str, Any]:
        """Get nanobot metadata for a skill (cached in frontmatter)."""
        raw_meta = self.get_skill_metadata(name) or {}
        return self._parse_nanobot_metadata(raw_meta.get("metadata"))

    def get_always_skills(self) -> list[str]:
        """Get skills marked as always=true that meet requirements."""
        return [
            entry["name"]
            for entry in self.list_skills(filter_unavailable=True)
            if (meta := self._read_metadata_from_path(entry["path"]) or {})
            and (
                self._parse_nanobot_metadata(meta.get("metadata")).get("always")
                or meta.get("always")
            )
        ]

    def get_skill_metadata(self, name: str) -> dict[str, object] | None:
        """
        Get metadata from a skill's frontmatter.

        Args:
            name: Skill name.

        Returns:
            Metadata dict or None.
        """
        return parse_skill_metadata(self.load_skill(name) or "")
