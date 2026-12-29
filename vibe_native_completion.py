"""Opt-in structured completion on the already-authenticated Vibe 3.x ACP session."""
import asyncio
import base64
import binascii
import json
from contextvars import ContextVar
from uuid import uuid4
from weakref import WeakSet

METHOD = "hermes/v1/complete"
IDLE_SECONDS = 35.0  # Bound silent vendor retries; streamed progress has a fresh window.
HEARTBEAT_SECONDS = 5.0  # Non-streamed calls report progress this often.
# Vibe 3.2.7 predates Mistral 5 Flash; its API controls sampling per reasoning effort.
_SAMPLING_CONTROLLED_MODELS = {"mistral-5-flash", "mistral-5-0-flash"}


def requested_effort(effort, support):
    """The caller's effort, only for a model whose levels Vibe knows: others (Mistral 5) reject some with HTTP 400."""
    if not effort or support is None:
        return None
    return "lowest" if effort in ("none", "minimal") else effort


def file_result_for_model(raw):
    """Re-encode the read_file display gutter as range metadata, not file text."""
    if not isinstance(raw, str):
        return raw
    try:
        result = json.loads(raw)
    except ValueError:
        return raw
    if (not isinstance(result, dict) or result.get("error") or result.get("success") is False
            or type(result.get("total_lines")) is not int or not isinstance(result.get("content"), str)
            or "first_content_line" in result):
        return raw
    parsed = [line.partition("|") for line in result["content"].split("\n")]
    prefix = parsed[0][0]
    if not prefix.isascii() or not prefix.isdecimal() or len(prefix) > 12:
        return raw
    start = int(prefix)
    if start < 1 or any(number != str(i) or not sep for i, (number, sep, _) in enumerate(parsed, start)):
        return raw
    # This is only the provider's projection. Hermes retains the original
    # numbered result, pagination, truncation markers and all other fields.
    result["content"] = "\n".join(text for _, _, text in parsed)
    result["first_content_line"] = start
    return json.dumps(result, ensure_ascii=False)


def _text(content):
    if isinstance(content, list):
        if any(not isinstance(p, dict) or p.get("type") != "text" for p in content):
            raise ValueError("Hermes native Vibe mode currently supports text messages only")
        content = "\n".join(p["text"] for p in content)
    if content is not None and not isinstance(content, str):
        raise ValueError("Invalid message content")
    return content or ""


def _has_image(content):
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") in {"image", "image_url"} for part in content
    )


def _image_block(part):
    from mistralai_vibe_local_harness import protocol as p

    if part.get("type") == "image":
        data = part.get("data")
        mime_type = part.get("mime_type") or part.get("mimeType")
    else:
        image_url = part.get("image_url")
        if isinstance(image_url, dict):
            image_url = image_url.get("url")
        if not isinstance(image_url, str) or not image_url.startswith("data:"):
            raise ValueError("Invalid image input: expected a base64 data URL, otherwise text messages only")
        header, separator, data = image_url.partition(",")
        if not separator or not header.endswith(";base64"):
            raise ValueError("Vibe image input requires a base64 data URL")
        mime_type = header[len("data:"):-len(";base64")]
    if not isinstance(data, str) or not data:
        raise ValueError("Image data is empty")
    if not isinstance(mime_type, str) or not mime_type.startswith("image/"):
        raise ValueError("Invalid image MIME type")
    try:
        base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image data") from exc
    return p.RustImageContentBlock(data=data, mime_type=mime_type)


def _message_content(content):
    from mistralai_vibe_local_harness import protocol as p

    if not _has_image(content):
        return [p.RustTextContentBlock(text=_text(content))]
    if not isinstance(content, list):
        raise ValueError("Invalid message content")
    blocks = []
    for part in content:
        if not isinstance(part, dict):
            raise ValueError("Invalid message content part")
        kind = part.get("type")
        if kind == "text":
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("Invalid text content")
            if text:
                blocks.append(p.RustTextContentBlock(text=text))
        elif kind in {"image", "image_url"}:
            blocks.append(_image_block(part))
        else:
            raise ValueError(f"Unsupported message content type {kind!r}")
    return blocks or [p.RustTextContentBlock(text="")]


def prepare_messages(rows):
    from mistralai_vibe_local_harness import protocol as p

    messages = []
    tool_names = {}
    for row in rows:
        role = row["role"]
        if role in ("system", "developer"):
            if text := _text(row.get("content")):
                messages.append(p.RustSystemMessage(content=[p.RustTextContentBlock(text=text)]))
        elif role == "user":
            messages.append(p.RustUserMessage(content=_message_content(row.get("content"))))
        elif role == "assistant":
            parts = []
            if reasoning := row.get("reasoning_content") or row.get("reasoning"):
                parts.append(p.RustReasoningPart(content=[p.RustReasoningTextContent(text=reasoning)]))
            if text := _text(row.get("content")):
                parts.append(p.RustTextContentBlock(text=text))
            for call in row.get("tool_calls") or ():
                function = call["function"]
                raw = function.get("arguments") or "{}"
                try:
                    arguments = p.RustJsonToolArguments(raw=raw, value=json.loads(raw))
                except ValueError as exc:
                    arguments = p.RustInvalidJsonToolArguments(raw=raw, error=str(exc))
                tool_names[call["id"]] = function["name"]
                parts.append(p.RustModelToolCallPart(id=call["id"], name=function["name"], arguments=arguments))
            if parts:
                messages.append(p.RustAssistantMessage(content=parts))
        elif role == "tool":
            name = tool_names.get(row.get("tool_call_id")) or row.get("name") or ""
            content = row.get("content")
            if name == "read_file":
                content = file_result_for_model(content)
            messages.append(p.RustToolMessage(
                tool_call_id=row["tool_call_id"], name=name, outcome="success",
                content=_message_content(content),
            ))
        else:
            raise ValueError(f"Unsupported message role {role!r}")
    return messages


def prepare_tools(rows):
    from mistralai_vibe_local_harness.protocol import RustToolDefinition

    tools = []
    for row in rows:
        function = row.get("function") or {}
        description = function.get("description") or ""
        if function.get("name") == "read_file":
            description += (
                " When first_content_line is present, the content field has no display gutter;"
                " use first_content_line as its starting line number. Otherwise, the LINE_NUM|"
                " prefix is metadata, not part of the file; omit it when returning the contents."
            )
        tools.append(RustToolDefinition(
            name=function["name"], description=description,
            parameters=function.get("parameters") or {"type": "object", "properties": {}},
        ))
    return tools


def select_tools(tools, choice):
    if choice == "none":
        return []
    if isinstance(choice, dict):
        name = choice["function"]["name"]
        selected = [tool for tool in tools if tool.name == name]
        if not selected:
            raise ValueError("Requested tool was not supplied")
        return selected
    if choice in (None, "auto", "required", "any"):
        return tools  # The 3.x adapter has no tool_choice: "required" degrades to auto.
    raise ValueError("Unsupported tool choice")


def reply_from_result(result, model_alias):
    from mistralai_vibe_local_harness import protocol as p

    text = "".join(part.text for part in result.parts if isinstance(part, p.RustTextContentBlock))
    reasoning = "".join(
        item.text for part in result.parts if isinstance(part, p.RustReasoningPart)
        for item in part.content if hasattr(item, "text")
    )
    calls = [{"id": part.id, "type": "function", "function": {"name": part.name, "arguments": part.arguments_json}}
             for part in result.parts if isinstance(part, p.RustCompletionResultToolCallPart)]
    message = {"content": text or None}
    if reasoning:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = calls
    usage = result.usage
    return dict(message=message, model=model_alias,
                usage={"prompt_tokens": usage.input_tokens, "completion_tokens": usage.output_tokens,
                       "cached_tokens": usage.cached_input_tokens},
                finishReason=str(result.finish_reason))


def install(agent_class):
    from typing import Any, cast

    import pydantic
    from acp.schema import AgentMessageChunk, AgentThoughtChunk, TextContentBlock
    from mistralai_vibe_local_harness.vibe import LocalModelRoute, LocalRuntimeAdapterConfig, ProviderAuthRequired
    from mistralai_vibe_local_harness.vibe.adapters import mistral as mistral_adapter
    from mistralai_vibe_local_harness.vibe.adapters._tool_call_finish import MalformedToolCalls
    from mistralai_vibe_local_harness.vibe.adapters.mistral import execute_mistral_completion
    from vibe.acp.exceptions import InvalidRequestError
    from vibe.app_server._unified_harness_backend_adapter import UnifiedHarnessBackendAdapter
    from vibe.core.llm.completion import CompletionTransport, _compile_reasoning
    from vibe.core.llm.reasoning import profile_thinking
    from vibe.core.telemetry.build_metadata import build_request_metadata
    from vibe.core.tools.mcp.registry import MCPRegistry
    from vibe.utils.http import harness_client_certificate
    from vibe.utils.session_environment import credential_variables

    adapters = WeakSet()
    original_init = UnifiedHarnessBackendAdapter.__init__
    original_extension = agent_class.ext_method
    original_sampling = mistral_adapter._sampling
    response_format = ContextVar("response_format", default=None)
    sign_in_error = "Hermes native completion requires Vibe's standard Mistral sign-in"

    def register(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        adapters.add(self)

    def sampling(route):
        # Vibe has no response_format; its adapter spreads this dict into the Mistral SDK request.
        wanted = response_format.get()
        return original_sampling(route) | ({"response_format": wanted} if wanted else {})

    def adapter_for(session_id):
        for adapter in list(adapters):
            try:
                if adapter.session_id == session_id:
                    return adapter
            except Exception:  # A half-built adapter may not have its session id yet.
                continue
        raise InvalidRequestError("Hermes native completion requires Vibe's in-process session")

    async def complete(self, params):
        session = self._get_session(params.get("sessionId"))
        ctx = adapter_for(session.id)._utility_call_context()
        model = ctx.config.get_active_model()
        if params.get("model") not in (None, model.alias):
            raise InvalidRequestError("Vibe runtime did not activate the requested model")
        provider = ctx.config.get_provider_for_model(model)
        if str(provider.backend) != "mistral" or ctx.credentials is None:
            raise InvalidRequestError(sign_in_error)
        credentials = ctx.credentials.for_provider(provider.name)
        credential = await credentials.resolve()
        if isinstance(credential, ProviderAuthRequired):
            raise InvalidRequestError(credential.message)
        try:
            messages = prepare_messages(params["messages"])
            tools = select_tools(prepare_tools(params.get("tools") or []), params.get("toolChoice"))
        except (KeyError, TypeError, ValueError, pydantic.ValidationError) as exc:
            raise InvalidRequestError(str(exc)) from exc
        # Same adapter config and route as vibe.core.llm.completion.complete_once.
        transport = CompletionTransport.from_config(ctx.config, http_transport_pool=ctx.http_transport_pool)
        config = LocalRuntimeAdapterConfig(
            provider=provider.name,
            backend=str(provider.backend),
            api_style=provider.api_style,
            base_url=provider.api_base,
            max_tokens=params.get("maxTokens"),
            reasoning_field_name=provider.reasoning_field_name,
            emits_finish_reason=provider.emits_finish_reason,
            tool_result_images=provider.sends_tool_result_images,
            extra_headers=dict(provider.resolved_headers(credential_variables(credentials))),
            project_id=provider.project_id,
            region=provider.region,
            timeout_s=transport.timeout_s,
            stream_idle_timeout_s=transport.stream_idle_timeout_s,
            retry_max_elapsed_time_s=transport.retry_budget_s,
            enable_system_trust_store=transport.enable_system_trust_store,
            completion_budget=None,
            client_certificate=harness_client_certificate(transport.client_certificate),
            http_transport_pool=cast(Any, transport.http_transport_pool),
        )
        compiled = _compile_reasoning(model, config)
        temperature = params.get("temperature")
        route = LocalModelRoute(
            model=model.name,
            temperature=model.temperature if temperature is None else temperature,
            top_p=model.top_p if temperature is None else (1.0 if temperature == 0 else None),
            thinking=profile_thinking(compiled),
            reasoning=compiled.profile.format.reasoning,
            picks_own_sampling=(
                compiled.profile.format.picks_own_sampling or model.name in _SAMPLING_CONTROLLED_MODELS
            ),
            request_thinking=requested_effort(params.get("reasoningEffort"), compiled.profile.format.reasoning),
            max_output_tokens=model.max_output_tokens,
            pricing=None,
        )
        metadata = build_request_metadata(
            launch_context=ctx.launch_context, session_id=ctx.session_id, call_type="main_call",
        ).model_dump(exclude_none=True)
        metadata["message_id"] = str(uuid4())
        stream = params.get("stream")
        message_id = str(uuid4())
        response_format.set(params.get("responseFormat"))

        try:
            async with asyncio.timeout(IDLE_SECONDS) as watchdog:
                last_beat = 0.0

                async def on_delta(delta):
                    nonlocal last_beat
                    now = asyncio.get_running_loop().time()
                    watchdog.reschedule(now + IDLE_SECONDS)
                    if not stream:
                        # The caller's stall watchdog counts only session updates: without one, any
                        # non-streamed reply longer than its window is cut off while the model still writes.
                        if now - last_beat >= HEARTBEAT_SECONDS:
                            last_beat = now
                            await self.client.session_update(session_id=session.id, update=AgentThoughtChunk(
                                session_update="agent_thought_chunk", message_id=message_id,
                                content=TextContentBlock(type="text", text="inference in progress")))
                        return
                    if delta.text:
                        update = AgentMessageChunk(
                            session_update="agent_message_chunk", message_id=message_id,
                            content=TextContentBlock(type="text", text=delta.text))
                    elif delta.reasoning or delta.tool_call:
                        # Forward the model's reasoning as progress; a keepalive when only a tool call arrived.
                        update = AgentThoughtChunk(
                            session_update="agent_thought_chunk", message_id=message_id,
                            content=TextContentBlock(type="text", text=delta.reasoning or "inference in progress"))
                    else:
                        return
                    await self.client.session_update(session_id=session.id, update=update)

                result = await execute_mistral_completion(
                    messages, tools, config, credential, route, stream=True, metadata=metadata,
                    on_delta=on_delta, malformed=MalformedToolCalls(),
                )
        except TimeoutError as exc:
            raise InvalidRequestError("Mistral Vibe sent no completion progress for 35 seconds") from exc
        except InvalidRequestError:
            raise
        except Exception as exc:
            raise InvalidRequestError(str(exc)) from exc
        return reply_from_result(result, model.alias)

    async def extension(self, method, params):
        if method != METHOD:
            return await original_extension(self, method, params)
        return await complete(self, params)

    async def reject_prompt(self, *args, **kwargs):
        raise InvalidRequestError("The Vibe agent loop is disabled: Hermes owns the tool loop")

    async def no_vibe_mcp_tools(self, *args, **kwargs):
        # Discovery can start a configured stdio server even without a tool call.
        # All MCP processes and tools for this chat belong to Hermes instead.
        return {}

    mistral_adapter._sampling = sampling
    UnifiedHarnessBackendAdapter.__init__ = register
    MCPRegistry.get_tools_async = no_vibe_mcp_tools
    agent_class.ext_method = extension
    agent_class.prompt = reject_prompt
