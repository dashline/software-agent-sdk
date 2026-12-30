"""Tests for agent-server ConversationState provenance tag persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from openhands.agent_server.config import Config
from openhands.agent_server.conversation_service import ConversationService
from openhands.agent_server.models import (
    StartConversationRequest,
    UpdateConversationRequest,
)
from openhands.agent_server.persistence import ServerStores
from openhands.sdk import LLM, Agent
from openhands.sdk.profiles import OpenHandsAgentProfile
from openhands.sdk.conversation.provenance import (
    PROVENANCE_DIR_ENV,
    provenance_file_path,
)
from openhands.sdk.conversation.types import (
    AGENT_PROFILE_TAG_KEY,
    PARENT_CONVERSATION_TAG_KEY,
)
from openhands.sdk.workspace import LocalWorkspace


@pytest.mark.asyncio
async def test_agent_server_persists_parent_and_profile_tags_on_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(PROVENANCE_DIR_ENV, str(tmp_path / "prov"))
    conversations_dir = tmp_path / "conversations"
    conversations_dir.mkdir()
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    stores_dir = tmp_path / "stores"
    stores_dir.mkdir()

    config = Config(
        llm_profiles_dir=str(stores_dir / "llm-profiles"),
        agent_profiles_dir=str(stores_dir / "agent-profiles"),
        settings_path=str(stores_dir / "settings.json"),
        projects_path=str(stores_dir / "projects.json"),
    )
    stores = ServerStores.from_config(config)
    stores.llm_profiles.save(
        "infer-ide-auto",
        LLM(model="openai/ide/auto", api_key=SecretStr("synthetic-only")),
    )
    worker_profile = OpenHandsAgentProfile(
        name="project-worker",
        llm_profile_ref="infer-ide-auto",
    )
    stores.agent_profiles.save(worker_profile)

    service = ConversationService(
        conversations_dir=conversations_dir,
        stores=stores,
    )
    async with service:
        parent_req = StartConversationRequest(
            agent=Agent(llm=LLM(model="gpt-4o", usage_id="test-llm"), tools=[]),
            workspace=LocalWorkspace(working_dir=str(workspace_dir)),
            tags={"env": "bench"},
        )
        parent_info, _ = await service.start_conversation(parent_req)
        parent_es = await service._get_or_load_event_service(parent_info.id)
        assert parent_es is not None
        parent_state = await parent_es.get_state()
        assert parent_state.tags == {"env": "bench"}
        assert PARENT_CONVERSATION_TAG_KEY not in parent_state.tags

        child_req = StartConversationRequest(
            agent_profile_id=worker_profile.id,
            workspace=LocalWorkspace(working_dir=str(workspace_dir)),
            parent_conversation_id=parent_info.id,
            tags={"env": "bench"},
        )
        child_info, _ = await service.start_conversation(child_req)
        # StoredConversation / ConversationInfo tags remain clean for API consumers.
        assert child_info.tags == {"env": "bench"}
        assert child_info.launched_agent_profile is not None
        assert child_info.launched_agent_profile.name == "project-worker"

        child_es = await service._get_or_load_event_service(child_info.id)
        assert child_es is not None
        child_state = await child_es.get_state()
        assert child_state.tags[PARENT_CONVERSATION_TAG_KEY] == str(parent_info.id)
        assert child_state.tags[AGENT_PROFILE_TAG_KEY] == "project-worker"
        assert child_state.tags["env"] == "bench"

        sidecar = json.loads(
            provenance_file_path(child_info.id).read_text(encoding="utf-8")
        )
        assert sidecar["parent_conversation_id"] == str(parent_info.id)
        assert sidecar["agent_profile"] == "project-worker"

        # Client tag updates preserve server provenance tags on ConversationState.
        updated = await service.update_conversation(
            child_info.id,
            UpdateConversationRequest(tags={"env": "prod"}),
        )
        assert updated is True
        child_state_after = await child_es.get_state()
        assert child_state_after.tags["env"] == "prod"
        assert child_state_after.tags[PARENT_CONVERSATION_TAG_KEY] == str(
            parent_info.id
        )
        assert child_state_after.tags[AGENT_PROFILE_TAG_KEY] == "project-worker"

    # Resuming from disk in a fresh service preserves provenance tags on state.
    async with ConversationService(
        conversations_dir=conversations_dir,
        stores=stores,
    ) as resumed:
        resumed_es = await resumed._get_or_load_event_service(child_info.id)
        assert resumed_es is not None
        resumed_state = await resumed_es.get_state()
        assert resumed_state.tags["env"] == "prod"
        assert resumed_state.tags[PARENT_CONVERSATION_TAG_KEY] == str(parent_info.id)
        assert resumed_state.tags[AGENT_PROFILE_TAG_KEY] == "project-worker"
