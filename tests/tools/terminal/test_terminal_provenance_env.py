"""Tests for TerminalTool.create runtime provenance environment exports."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import SecretStr

from openhands.sdk.agent import Agent
from openhands.sdk.conversation.provenance import (
    PROVENANCE_DIR_ENV,
    provenance_file_path,
)
from openhands.sdk.conversation.state import ConversationState
from openhands.sdk.conversation.types import (
    AGENT_PROFILE_TAG_KEY,
    PARENT_CONVERSATION_TAG_KEY,
)
from openhands.sdk.llm import LLM
from openhands.sdk.workspace import LocalWorkspace
from openhands.tools.terminal import TerminalAction, TerminalTool


def _make_state(
    workspace: Path, *, tags: dict[str, str] | None = None
) -> ConversationState:
    llm = LLM(model="openai/ide/auto", api_key=SecretStr("test-key"), usage_id="test")
    agent = Agent(llm=llm, tools=[])
    return ConversationState.create(
        id=uuid4(),
        agent=agent,
        workspace=LocalWorkspace(working_dir=str(workspace)),
        tags=tags,
    )


def test_terminal_tool_exports_standalone_provenance_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    prov_dir = tmp_path / "prov"
    monkeypatch.setenv(PROVENANCE_DIR_ENV, str(prov_dir))
    workspace = tmp_path / "ws"
    workspace.mkdir()

    state = _make_state(workspace)
    tools = TerminalTool.create(state, terminal_type="subprocess")
    tool = tools[0]
    try:
        assert tool.executor is not None
        obs = tool.executor(
            TerminalAction(
                command=(
                    'printf "HARNESS=%s\\nCONV=%s\\nPARENT=%s\\n'
                    'PROFILE=%s\\nFILE=%s\\n" '
                    '"$OH_HARNESS" "$OH_CONVERSATION_ID" '
                    '"$OH_PARENT_CONVERSATION_ID" "$OH_AGENT_PROFILE" '
                    '"$OH_PROVENANCE_FILE"'
                )
            )
        )
        expected_file = str(provenance_file_path(state.id))
        assert f"HARNESS=openhands\n" in obs.text
        assert f"CONV={state.id}\n" in obs.text
        assert "PARENT=\n" in obs.text
        assert "PROFILE=\n" in obs.text
        assert f"FILE={expected_file}\n" in obs.text

        sidecar = json.loads(Path(expected_file).read_text(encoding="utf-8"))
        assert sidecar["harness"] == "openhands"
        assert sidecar["conversation_id"] == str(state.id)
        assert sidecar["parent_conversation_id"] is None
        assert sidecar["agent_profile"] is None
        assert sidecar["route"] == "ide/auto"
    finally:
        if tool.executor is not None:
            tool.executor.close()


def test_terminal_tool_exports_parent_and_profile_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    prov_dir = tmp_path / "prov"
    monkeypatch.setenv(PROVENANCE_DIR_ENV, str(prov_dir))
    workspace = tmp_path / "ws"
    workspace.mkdir()

    parent_id = uuid4()
    state = _make_state(
        workspace,
        tags={
            PARENT_CONVERSATION_TAG_KEY: str(parent_id),
            AGENT_PROFILE_TAG_KEY: "worker",
        },
    )
    tools = TerminalTool.create(state, terminal_type="subprocess")
    tool = tools[0]
    try:
        assert tool.executor is not None
        obs = tool.executor(
            TerminalAction(
                command=(
                    'printf "PARENT=%s\\nPROFILE=%s\\n" '
                    '"$OH_PARENT_CONVERSATION_ID" "$OH_AGENT_PROFILE"'
                )
            )
        )
        assert f"PARENT={parent_id}\n" in obs.text
        assert "PROFILE=worker\n" in obs.text

        sidecar = json.loads(
            provenance_file_path(state.id).read_text(encoding="utf-8")
        )
        assert sidecar["parent_conversation_id"] == str(parent_id)
        assert sidecar["agent_profile"] == "worker"
    finally:
        if tool.executor is not None:
            tool.executor.close()
