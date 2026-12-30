"""Tests for runtime provenance tracking and X-Ide-Model capture."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from uuid import uuid4

import pytest
from pydantic import SecretStr

from openhands.sdk import LLM, Agent, Conversation
from openhands.sdk.conversation.provenance import (
    PROVENANCE_DIR_ENV,
    extract_route_alias,
    init_provenance_file,
    normalize_model_slug,
    provenance_file_path,
    resolve_served_model,
    update_provenance_file,
)
from openhands.sdk.conversation.types import (
    AGENT_PROFILE_TAG_KEY,
    PARENT_CONVERSATION_TAG_KEY,
)
from openhands.sdk.llm import Message, TextContent


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("openai/qwen4-35b-a3b", "qwen4-35b-a3b"),
        ("infer-muse-v2", "muse-v2"),
        ("openai/infer-deepseek-v3.2", "deepseek-v3.2"),
        ("Qwen4-35B-A3B", "qwen4-35b-a3b"),
        ("openai/ide/auto", None),
        ("ide/auto", None),
        ("human", None),
        ("router", None),
        ("unknown", None),
        ("default", None),
        ("   ", None),
        (None, None),
        ("bad model/name", None),
    ],
)
def test_normalize_model_slug(raw, expected):
    assert normalize_model_slug(raw) == expected


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("openai/ide/auto", "ide/auto"),
        ("openai/ide/muse", "ide/muse"),
        ("openai/ide/smart", "ide/smart"),
        ("openai/ide/qwen4", "ide/qwen4"),
        ("ide/auto", "ide/auto"),
        ("openai/qwen4-35b-a3b", None),
        ("router", None),
        (None, None),
    ],
)
def test_extract_route_alias(configured, expected):
    assert extract_route_alias(configured) == expected


def test_resolve_served_model_precedence():
    assert resolve_served_model(
        "openai/qwen4-35b-a3b", "ide/auto", "openai/ide/auto"
    ) == ("ide/auto", "qwen4-35b-a3b", True)
    assert resolve_served_model(None, "infer-muse-v2", "openai/ide/auto") == (
        "ide/auto",
        "muse-v2",
        True,
    )
    assert resolve_served_model(None, "ide/auto", "openai/ide/auto") == (
        "ide/auto",
        "ide-auto",
        False,
    )
    assert resolve_served_model(None, None, "openai/deepseek-v3.2") == (
        None,
        "deepseek-v3.2",
        True,
    )


def test_update_provenance_file_tracks_route_and_prior_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(PROVENANCE_DIR_ENV, str(tmp_path))
    conv_id = uuid4()
    parent_id = uuid4()

    init_provenance_file(
        conv_id,
        parent_conversation_id=parent_id,
        agent_profile="worker",
        configured_model="openai/ide/auto",
    )

    # Initial fallback without header or concrete resp.model does not pollute prior_models.
    rec0 = update_provenance_file(
        conv_id,
        configured_model="openai/ide/auto",
        header_model=None,
        response_model="ide/auto",
    )
    assert rec0["served_model"] == "ide-auto"
    assert rec0["route"] == "ide/auto"
    assert rec0["prior_models"] == []

    # First concrete model replaces fallback cleanly.
    rec1 = update_provenance_file(
        conv_id,
        configured_model="openai/ide/auto",
        header_model="qwen4-35b-a3b",
        response_model="ide/auto",
    )
    assert rec1["served_model"] == "qwen4-35b-a3b"
    assert rec1["prior_models"] == []

    # Switch to a second concrete model records the first in prior_models.
    rec2 = update_provenance_file(
        conv_id,
        configured_model="openai/ide/auto",
        header_model="muse-v2",
        response_model="ide/auto",
    )
    assert rec2["served_model"] == "muse-v2"
    assert rec2["prior_models"] == ["qwen4-35b-a3b"]

    # Switching back to the earlier model keeps prior_models distinct without current.
    rec3 = update_provenance_file(
        conv_id,
        configured_model="openai/ide/auto",
        header_model="qwen4-35b-a3b",
        response_model="ide/auto",
    )
    assert rec3["served_model"] == "qwen4-35b-a3b"
    assert rec3["prior_models"] == ["muse-v2"]

    # Switching to a third pinned model clears route and accumulates prior_models in order.
    rec4 = update_provenance_file(
        conv_id,
        configured_model="openai/deepseek-v3.2",
        header_model=None,
        response_model="deepseek-v3.2",
    )
    assert rec4["served_model"] == "deepseek-v3.2"
    assert rec4["route"] is None
    assert rec4["prior_models"] == ["muse-v2", "qwen4-35b-a3b"]

    on_disk = json.loads(provenance_file_path(conv_id).read_text(encoding="utf-8"))
    assert on_disk == {
        "harness": "openhands",
        "conversation_id": str(conv_id),
        "parent_conversation_id": str(parent_id),
        "agent_profile": "worker",
        "configured_model": "openai/deepseek-v3.2",
        "route": None,
        "served_model": "deepseek-v3.2",
        "prior_models": ["muse-v2", "qwen4-35b-a3b"],
    }


@pytest.fixture
def infer_header_provider():
    plan: list[tuple[str | None, str | None]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            header_model, resp_model = (
                plan.pop(0) if plan else ("qwen4-35b-a3b", body["model"])
            )
            model_out = resp_model if resp_model is not None else body["model"]
            base = {"id": "prov-1", "model": model_out, "created": 1}
            responses_api = self.path.endswith("/responses")
            if responses_api:
                response = {
                    "id": base["id"],
                    "model": model_out,
                    "created_at": 1,
                    "object": "response",
                    "status": "completed",
                    "output": [
                        {
                            "id": "msg-1",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "ok"}],
                        }
                    ],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "total_tokens": 15,
                    },
                }
                if body.get("stream"):
                    event = {"type": "response.completed", "response": response}
                    payload = f"data: {json.dumps(event)}\n\n".encode()
                    content_type = "text/event-stream"
                else:
                    payload = json.dumps(response).encode()
                    content_type = "application/json"
            elif body.get("stream"):
                chunks = [
                    dict(
                        base,
                        object="chat.completion.chunk",
                        choices=[
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": "ok"},
                                "finish_reason": None,
                            }
                        ],
                    ),
                    dict(
                        base,
                        object="chat.completion.chunk",
                        choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    ),
                ]
                text = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
                payload = (text + "data: [DONE]\n\n").encode()
                content_type = "text/event-stream"
            else:
                payload = json.dumps(
                    dict(
                        base,
                        object="chat.completion",
                        choices=[
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                            }
                        ],
                        usage={
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                        },
                    )
                ).encode()
                content_type = "application/json"

            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            if header_model is not None:
                self.send_header("X-Ide-Model", header_model)
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", plan
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("use_async", [False, True])
async def test_x_ide_model_header_captured_over_http(
    infer_header_provider, api, streaming, use_async
):
    base_url, plan = infer_header_provider
    plan.append(("qwen4-35b-a3b", "ide/auto"))
    observed: list[tuple[str, str | None, str | None]] = []

    llm = LLM(
        model="openai/ide/auto",
        api_key=SecretStr("synthetic-only"),
        base_url=base_url,
        stream=streaming,
        num_retries=0,
        max_output_tokens=16,
    )
    llm.telemetry.set_provenance_callback(
        lambda cfg, hdr, resp_m: observed.append((cfg, hdr, resp_m))
    )
    messages = [Message(role="user", content=[TextContent(text="Say ok.")])]
    cb = (lambda _: None) if streaming else None
    if api == "chat":
        if use_async:
            await llm.acompletion(messages, on_token=cb)
        else:
            llm.completion(messages, on_token=cb)
    else:
        if use_async:
            await llm.aresponses(messages, on_token=cb)
        else:
            llm.responses(messages, on_token=cb)

    assert observed == [("openai/ide/auto", "qwen4-35b-a3b", "ide/auto")]


def test_local_conversation_writes_provenance_and_ignores_auxiliary_llm(
    infer_header_provider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(PROVENANCE_DIR_ENV, str(tmp_path / "prov"))
    base_url, plan = infer_header_provider
    plan.extend(
        [
            ("qwen4-35b-a3b", "ide/auto"),
            (None, "muse-v2"),
            ("auxiliary-tiny-model", "auxiliary-tiny-model"),
        ]
    )

    workspace = tmp_path / "ws"
    workspace.mkdir()
    parent_id = uuid4()
    conv_id = uuid4()

    agent_llm = LLM(
        model="openai/ide/auto",
        api_key=SecretStr("synthetic-only"),
        base_url=base_url,
        stream=True,
        num_retries=0,
        max_output_tokens=16,
    )
    agent = Agent(llm=agent_llm, tools=[])
    conversation = Conversation(
        agent=agent,
        workspace=str(workspace),
        conversation_id=conv_id,
        visualizer=None,
        tags={
            PARENT_CONVERSATION_TAG_KEY: str(parent_id),
            AGENT_PROFILE_TAG_KEY: "project-worker",
        },
    )
    conversation._ensure_agent_ready()

    msgs = [Message(role="user", content=[TextContent(text="Turn 1")])]
    agent_llm.completion(
        msgs,
        on_token=lambda _: None,
        call_context=conversation.get_llm_call_context(),
    )
    agent_llm.completion(
        msgs,
        on_token=lambda _: None,
        call_context=conversation.get_llm_call_context(),
    )

    # Auxiliary LLM on the same registry must not overwrite agent provenance.
    aux_llm = LLM(
        model="openai/auxiliary-tiny-model",
        usage_id="condenser",
        api_key=SecretStr("synthetic-only"),
        base_url=base_url,
        stream=False,
        num_retries=0,
        max_output_tokens=16,
    )
    conversation.llm_registry.add(aux_llm)
    aux_llm.completion(msgs, call_context=conversation.get_llm_call_context())

    data = json.loads(provenance_file_path(conv_id).read_text(encoding="utf-8"))
    assert data == {
        "harness": "openhands",
        "conversation_id": str(conv_id),
        "parent_conversation_id": str(parent_id),
        "agent_profile": "project-worker",
        "configured_model": "openai/ide/auto",
        "route": "ide/auto",
        "served_model": "muse-v2",
        "prior_models": ["qwen4-35b-a3b"],
    }


def test_generate_title_with_default_usage_id_does_not_pollute_provenance(
    infer_header_provider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from openhands.sdk.conversation.title_utils import generate_title_from_message

    monkeypatch.setenv(PROVENANCE_DIR_ENV, str(tmp_path / "prov"))
    base_url, plan = infer_header_provider
    plan.extend(
        [
            ("muse-glimmer-1.5-30b-1m", "muse-glimmer-1.5-30b-1m"),
            ("qwen4-35b-a3b", "qwen4-35b-a3b"),
            ("qwen4-35b-a3b", "qwen4-35b-a3b"),
            ("muse-glimmer-1.5-30b-1m", "muse-glimmer-1.5-30b-1m"),
        ]
    )

    workspace = tmp_path / "ws"
    workspace.mkdir()
    conv_id = uuid4()

    agent_llm = LLM(
        model="openai/muse-glimmer-1.5-30b-1m",
        usage_id="default",
        api_key=SecretStr("synthetic-only"),
        base_url=base_url,
        stream=False,
        num_retries=0,
        max_output_tokens=16,
    )
    title_llm = LLM(
        model="openai/qwen4-35b-a3b",
        usage_id="default",
        api_key=SecretStr("synthetic-only"),
        base_url=base_url,
        stream=False,
        num_retries=0,
        max_output_tokens=16,
    )
    agent = Agent(llm=agent_llm, tools=[])
    conversation = Conversation(
        agent=agent,
        workspace=str(workspace),
        conversation_id=conv_id,
        visualizer=None,
        tags={AGENT_PROFILE_TAG_KEY: "default"},
    )
    conversation._ensure_agent_ready()

    user_msg = Message(role="user", content=[TextContent(text="Refactor helper")])
    conversation.send_message(user_msg)

    # Turn 1 by main agent LLM.
    agent_llm.completion([user_msg], call_context=conversation.get_llm_call_context())

    # Title generation via LocalConversation.generate_title with usage_id="default".
    title_a = conversation.generate_title(llm=title_llm)
    assert title_a

    # Auto-title path via generate_title_from_message with conversation call_context.
    title_b = generate_title_from_message(
        "Refactor helper",
        title_llm,
        call_context=conversation.get_llm_call_context(),
    )
    assert title_b

    # Turn 2 by main agent LLM — previously rotated qwen4-35b-a3b into prior_models.
    agent_llm.completion([user_msg], call_context=conversation.get_llm_call_context())

    data = json.loads(provenance_file_path(conv_id).read_text(encoding="utf-8"))
    assert data == {
        "harness": "openhands",
        "conversation_id": str(conv_id),
        "parent_conversation_id": None,
        "agent_profile": "default",
        "configured_model": "openai/muse-glimmer-1.5-30b-1m",
        "route": None,
        "served_model": "muse-glimmer-1.5-30b-1m",
        "prior_models": [],
    }
