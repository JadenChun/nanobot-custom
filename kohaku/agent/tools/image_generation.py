"""Image generation tool."""

from __future__ import annotations

import asyncio
import json
import os as os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from loguru import logger
from pydantic import Field

from kohaku.agent.tools.base import Tool, ToolResult, tool_parameters
from kohaku.agent.tools.filesystem import WriteFileTool
from kohaku.agent.tools.image_configuration import effective_image_configuration
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.tools.schema import (
    ArraySchema,
    IntegerSchema,
    StringSchema,
    tool_parameters_schema,
)
from kohaku.agent.turn import TurnContext
from kohaku.bus.events import (
    INBOUND_META_RUNTIME_CONTROL,
    RUNTIME_CONTROL_ACK,
    RUNTIME_CONTROL_IMAGE_GENERATION_RELOAD,
    InboundMessage,
)
from kohaku.bus.queue import MessageBus
from kohaku.config_base import Base
from kohaku.providers.image_generation import (
    MAX_REFERENCE_IMAGES,
    ImageGenerationError,
    ImageGenerationProvider,
    check_reference_image_budget,
    get_image_gen_provider,
    image_gen_provider_configs,
)
from kohaku.security.workspace_access import current_tool_workspace
from kohaku.utils.artifacts import (
    ArtifactError,
    generated_image_tool_result,
    media_artifact_ref,
    store_generated_image_artifact,
)
from kohaku.utils.helpers import detect_image_mime

if TYPE_CHECKING:
    from collections.abc import Callable

    from kohaku.agent.tools.context import ToolContext
    from kohaku.config.schema import ImageConfig, ProviderConfig


class ImageGenerationToolConfig(Base):
    """Image generation tool configuration."""
    configuration_source: Literal["legacy", "upstream"] = "upstream"
    enabled: bool = False
    provider: str = "openrouter"
    model: str = "openai/gpt-5.4-image-2"
    default_aspect_ratio: str = "1:1"
    default_image_size: str = "1K"
    max_images_per_turn: int = Field(default=4, ge=1, le=8)
    save_dir: str = "generated"


@tool_parameters(
    tool_parameters_schema(
        prompt=StringSchema(
            "Detailed image generation or edit prompt. Include style, subject, composition, colors, and constraints.",
            min_length=1,
        ),
        output_path=StringSchema("Optional legacy output file destination; requires count=1."),
        reference_images=ArraySchema(
            StringSchema("Local path of an existing image artifact or user-provided image to use as an edit reference."),
            description="Optional local image paths. Use generated artifact paths for iterative edits.",
            max_items=MAX_REFERENCE_IMAGES,
        ),
        aspect_ratio=StringSchema(
            "Optional output aspect ratio, e.g. 1:1, 16:9, 9:16, 4:3.",
        ),
        image_size=StringSchema(
            "Optional output size hint supported by the configured provider, e.g. 1K, 2K, 4K, or 1024x1024.",
        ),
        count=IntegerSchema(
            description="Number of images to generate in this turn.",
            minimum=1,
            maximum=8,
        ),
        required=["prompt"],
    )
)
class ImageGenerationTool(Tool):
    exposure = "deferred"
    namespace = "media"
    search_keywords = ("image", "picture", "generate", "draw", "illustration")
    """Generate persistent image artifacts through the configured image provider."""

    if TYPE_CHECKING:
        @property
        def parameters(self) -> dict[str, Any]:
            ...


    config_key = "image_generation"

    @classmethod
    def config_cls(cls):
        return ImageGenerationToolConfig

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return effective_image_configuration(ctx.config, ctx.image_generation_provider_configs).config.enabled

    @classmethod
    def create(cls, ctx: ToolContext) -> Tool:
        effective = effective_image_configuration(ctx.config, ctx.image_generation_provider_configs)
        return cls(
            workspace=ctx.workspace, config=effective.config, provider_configs=effective.providers,
            legacy_config=effective.legacy, write_tool=WriteFileTool.create(ctx),
            media_root=ctx.media_root,
        )

    def __init__(
        self,
        *,
        workspace: str | Path,
        config: ImageGenerationToolConfig,
        provider_config: ProviderConfig | None = None,
        provider_configs: dict[str, ProviderConfig] | None = None,
        legacy_config: ImageConfig | None = None,
        write_tool: WriteFileTool | None = None,
        media_root: Path | None = None,
    ) -> None:
        self.workspace = Path(workspace).expanduser()
        self.config = config
        self.legacy_config = legacy_config
        self.media_root = (
            Path(media_root).expanduser() if media_root is not None else None
        )
        self._write_tool = write_tool or WriteFileTool(workspace=self.workspace, allowed_dir=self.workspace)
        self.provider_configs = dict(provider_configs or {})
        if provider_config is not None and "openrouter" not in self.provider_configs:
            self.provider_configs["openrouter"] = provider_config

    @staticmethod
    def replacement_for(
        previous: ImageGenerationTool | None,
        *,
        workspace: str | Path,
        config: ImageGenerationToolConfig,
        provider_configs: dict[str, ProviderConfig],
        legacy_config: ImageConfig | None,
        make_writer: Callable[[], WriteFileTool],
        media_root: Path | None = None,
    ) -> ImageGenerationTool | None:
        """Construct the canonical reload replacement using the existing writer when present."""
        writer = previous._write_tool if previous else make_writer()
        return (
            ImageGenerationTool(
                workspace=workspace, config=config, provider_configs=provider_configs,
                legacy_config=legacy_config, write_tool=writer, media_root=media_root,
            ) if config.enabled else None
        )

    @property
    def name(self) -> str:
        return "generate_image"

    @property
    def description(self) -> str:
        return (
            "Generate or edit images and store them as persistent artifacts. "
            "Returns artifact ids and local paths. For edits, pass prior generated image paths "
            "or user image paths as reference_images."
        )

    def _provider_config(self) -> ProviderConfig | None:
        return self.provider_configs.get(self.config.provider)

    def _provider_client(self) -> ImageGenerationProvider | None:
        if self.legacy_config is not None and self.config.provider == "codex_cli":
            from kohaku.providers.codex_cli_image import CodexCLIImageGenerationClient
            return CodexCLIImageGenerationClient(self.legacy_config)
        provider = self._provider_config()
        cls = get_image_gen_provider(self.config.provider)
        if cls is None:
            return None
        kwargs: dict[str, Any] = {
            "api_key": provider.api_key if provider and isinstance(provider.api_key, str) else None,
            "api_base": provider.api_base if provider and isinstance(provider.api_base, str) else None,
            "extra_headers": provider.extra_headers
            if provider and isinstance(provider.extra_headers, dict) else None,
            "extra_body": provider.extra_body
            if provider and isinstance(provider.extra_body, dict) else None,
            "proxy": provider.proxy if provider and isinstance(provider.proxy, str) else None,
        }
        if self.legacy_config is not None and self.config.provider == "openrouter":
            kwargs["legacy_request"] = True
        return cls(**kwargs)

    def _resolve_reference_path(self, value: str) -> str:
        """Resolve one reference path without reading its content."""
        access = current_tool_workspace(self.workspace, restrict_to_workspace=True)
        workspace = access.project_path or self.workspace
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = workspace / candidate
        try:
            resolved = self._write_tool.resolve_read_path(str(candidate))
        except (OSError, PermissionError, ValueError) as exc:
            raise ImageGenerationError(
                "reference_images must be inside the workspace, a granted folder, "
                "or the nanobot media directory"
            ) from exc
        if not resolved.is_file():
            raise ImageGenerationError(f"reference image not found: {value}")
        return str(resolved)

    @staticmethod
    def _check_reference_mime(value: str, path: str) -> None:
        """Reject a non-image reference from its header bytes only."""
        try:
            with Path(path).open("rb") as handle:
                header = handle.read(16)
        except OSError as exc:
            raise ImageGenerationError(f"reference image is not readable: {value}") from exc
        if detect_image_mime(header) is None:
            raise ImageGenerationError(f"unsupported reference image: {value}")

    def _resolve_reference_image(self, value: str) -> str:
        """Resolve one reference image through the bounded reference path."""
        resolved = self._resolve_reference_images([value])
        if not resolved:
            raise ImageGenerationError(f"reference image not found: {value}")
        return resolved[0]

    def _resolve_reference_images(self, values: list[str] | None) -> list[str]:
        """Resolve the reference set inside its count and byte budget.

        The count limit applies to the supplied list before any path is
        resolved, the byte budget applies to resolved files before any content
        is read, and only then are image headers inspected.
        """
        supplied = [value for value in values or [] if value]
        if not supplied:
            return []
        if len(supplied) > MAX_REFERENCE_IMAGES:
            raise ImageGenerationError(
                "reference_images exceeds the reference count limit of "
                f"{MAX_REFERENCE_IMAGES} images"
            )
        resolved_by_value = [(value, self._resolve_reference_path(value)) for value in supplied]
        resolved = list(dict.fromkeys(path for _value, path in resolved_by_value))
        check_reference_image_budget(resolved)
        for value, path in resolved_by_value:
            self._check_reference_mime(value, path)
        return resolved

    async def execute(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        prompt: str,
        reference_images: list[str] | None = None,
        aspect_ratio: str | None = None,
        image_size: str | None = None,
        count: int | None = None,
        output_path: str | None = None,
        **kwargs: Any,
    ) -> str:
        requested = 1 if count is None else count
        if isinstance(requested, bool) or not isinstance(cast(object, requested), int) or not 1 <= requested <= self.config.max_images_per_turn:
            return ToolResult.error("Error: count is outside tools.imageGeneration.maxImagesPerTurn")
        if output_path is not None and requested != 1:
            return ToolResult.error("Error: output_path requires count=1")
        artifacts: list[dict[str, Any]] = []
        try:
            destination = self._output_destination(output_path) if output_path is not None else None
            refs = self._resolve_reference_images(reference_images)
            client = self._provider_client()
            if client is None:
                return ToolResult.error(f"Error: unsupported image generation provider '{self.config.provider}'")
            response = None
            while len(artifacts) < requested:
                response = await client.generate(
                    prompt=prompt,
                    model=self.config.model,
                    reference_images=refs,
                    aspect_ratio=aspect_ratio or self.config.default_aspect_ratio,
                    image_size=image_size or self.config.default_image_size,
                )
                if not response.images:
                    raise ImageGenerationError("image provider returned no images")
                for image_data_url in response.images:
                    artifact = store_generated_image_artifact(
                        image_data_url,
                        prompt=prompt,
                        model=self.config.model,
                        source_images=refs,
                        save_dir=self.config.save_dir,
                        provider=self.config.provider,
                        media_root=self.media_root,
                    )
                    artifacts.append(artifact)
                    if len(artifacts) >= requested:
                        break
            # requested is positive and artifacts start empty: a successful loop
            # always has a provider response, including multi-image responses.
            assert response is not None
            result = json.loads(generated_image_tool_result(artifacts))
            if destination is not None and output_path is not None:
                await self._publish_output(output_path, destination, Path(artifacts[0]["path"]))
                result.update(path=str(destination), size_bytes=destination.stat().st_size)
                if self.config.provider == "codex_cli":
                    result.update({key: response.raw[key] for key in ("provider", "source_path", "prompt")
                                   if key in response.raw})
            return ToolResult.with_media(
                json.dumps(result, ensure_ascii=False),
                [media_artifact_ref(artifact) for artifact in artifacts],
            )
        except (ArtifactError, ImageGenerationError, OSError, ValueError) as exc:
            retained = f"; retained artifacts: {json.dumps(artifacts)}" if artifacts else ""
            if artifacts:
                return ToolResult(
                    f"Error: {exc}{retained}",
                    is_error=True,
                    media_artifacts=tuple(media_artifact_ref(artifact) for artifact in artifacts),
                )
            return ToolResult.error(f"Error: {exc}")

    def _output_request(self, value: str) -> str:
        if not value.strip():
            raise ImageGenerationError("output_path must not be empty")
        requested = Path(value).expanduser()
        workspace = self.workspace.resolve()
        generated = workspace / "generated_images"
        if not requested.is_absolute():
            requested = generated / requested.name
        elif requested.is_relative_to(workspace) and not requested.is_relative_to(generated):
            requested = generated / requested.name
        return str(requested)

    def _output_destination(self, value: str) -> Path:
        return self._write_tool.resolve_write_path(self._output_request(value))

    async def _publish_output(self, value: str, destination: Path, artifact: Path) -> None:
        await self._write_tool.publish_binary_output(
            destination,
            destination_request=lambda: str(self._output_destination(value)),
            read_bytes=artifact.read_bytes,
            destination_changed_error=lambda: ImageGenerationError(
                "output destination changed during generation"
            ),
        )

    async def execute_with_context(self, context: TurnContext, **kwargs: Any) -> Any:
        async with self._write_tool.execution_owner_scope(context.lock_owner or context.run_id):
            return await self.execute(**kwargs)


async def reload_image_generation_tool(state: Any, registry: ToolRegistry) -> dict[str, Any]:
    """Apply the persisted image configuration to the running agent."""
    try:
        from kohaku.config.loader import load_config, resolve_config_env_vars

        config_path = getattr(state, "_config_path", None)
        config = resolve_config_env_vars(load_config(config_path), config_path=config_path)
        effective = effective_image_configuration(config.tools, image_gen_provider_configs(config))
        tool_config = effective.config
        provider_configs = effective.providers
    except Exception as exc:
        logger.warning("Image generation hot reload could not read config: {}", exc)
        return {
            "ok": False,
            "message": "Could not reload image generation config.",
            "requires_restart": True,
            "error": str(exc),
        }

    previous = registry.get("generate_image")
    if previous is not None and not isinstance(previous, ImageGenerationTool):
        raise ValueError("Image reload conflicts with a noncanonical tool")
    from kohaku.agent.tools.context import ToolContext

    dependencies = getattr(state, "_fork_tool_dependencies", None)
    if previous is None and dependencies is None and getattr(state, "resource_policy", None) is not None:
        return {"ok": False, "requires_restart": True,
                "message": "Image reload requires the owning tool construction dependencies."}
    next_tool = ImageGenerationTool.replacement_for(
        previous, workspace=state.workspace, config=tool_config, provider_configs=provider_configs,
        legacy_config=effective.legacy,
        media_root=getattr(state, "media_root", None),
        make_writer=lambda: WriteFileTool.create(ToolContext(
            config=config.tools, workspace=str(state.workspace), fork_dependencies=dependencies,
            file_state_store=getattr(state, "_file_state_store", None),
            media_root=getattr(state, "media_root", None),
        )),
    )

    state.tools_config.image_generation = tool_config
    state._image_generation_provider_configs = provider_configs
    if next_tool is not None:
        if previous is None:
            registry.register(next_tool)
        else:
            registry.replace(next_tool)
    else:
        registry.unregister("generate_image")

    logger.info(
        "Image generation config reloaded: enabled={} provider={} model={}",
        tool_config.enabled,
        tool_config.provider,
        tool_config.model,
    )
    return {
        "ok": True,
        "message": "Image generation settings applied without restarting nanobot.",
        "enabled": tool_config.enabled,
        "provider": tool_config.provider,
        "model": tool_config.model,
        "requires_restart": False,
    }


async def request_image_generation_reload(
    bus: MessageBus,
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Ask the running agent loop to refresh its image generation tool."""
    loop = asyncio.get_running_loop()
    ack: asyncio.Future[dict[str, Any]] = loop.create_future()
    await bus.publish_inbound(
        InboundMessage(
            channel="system",
            sender_id="webui-settings",
            chat_id="runtime",
            content=RUNTIME_CONTROL_IMAGE_GENERATION_RELOAD,
            metadata={
                INBOUND_META_RUNTIME_CONTROL: RUNTIME_CONTROL_IMAGE_GENERATION_RELOAD,
                RUNTIME_CONTROL_ACK: ack,
            },
        )
    )
    try:
        result = await asyncio.wait_for(ack, timeout=timeout)
    except asyncio.TimeoutError:
        return {
            "ok": False,
            "message": "Image generation hot reload timed out.",
            "requires_restart": True,
        }
    if not isinstance(cast(object, result), dict):
        return {
            "ok": False,
            "message": "Image generation hot reload returned an unexpected response.",
            "requires_restart": True,
        }
    return result


async def handle_runtime_control(
    state: Any,
    msg: InboundMessage,
    registry: ToolRegistry,
) -> bool:
    """Handle an in-process image generation reload request."""
    metadata = msg.metadata
    if metadata.get(INBOUND_META_RUNTIME_CONTROL) != RUNTIME_CONTROL_IMAGE_GENERATION_RELOAD:
        return False

    ack = metadata.get(RUNTIME_CONTROL_ACK)
    try:
        result = await reload_image_generation_tool(state, registry)
    except Exception as exc:
        logger.exception("Image generation hot reload failed")
        result = {
            "ok": False,
            "message": "Image generation hot reload failed.",
            "requires_restart": True,
            "error": str(exc),
        }
    if isinstance(ack, asyncio.Future) and not ack.done():
        cast(asyncio.Future[Any], ack).set_result(result)
    return True
