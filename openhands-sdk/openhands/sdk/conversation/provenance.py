"""Runtime provenance tracking for OpenHands conversations.

Captures the concrete model actually served by the LLM backend (preferring
Infer's ``X-Ide-Model`` response header, falling back to ``resp.model`` and
then the configured model) and persists an atomic JSON sidecar under
``~/.openhands/runtime-provenance/<conversation-id>.json`` so git hooks and
other local tools can stamp accurate provenance trailers.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openhands.sdk.conversation.types import (
    AGENT_PROFILE_TAG_KEY,
    PARENT_CONVERSATION_TAG_KEY,
)
from openhands.sdk.logger import get_logger


if TYPE_CHECKING:
    from openhands.sdk.conversation.state import ConversationState


logger = get_logger(__name__)

HARNESS_NAME = "openhands"
PROVENANCE_DIR_ENV = "OH_PROVENANCE_DIR"
DEFAULT_PROVENANCE_DIR = Path.home() / ".openhands" / "runtime-provenance"

_MODEL_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_ROUTE_ALIAS_RE = re.compile(r"^ide/[a-z0-9][a-z0-9._-]*$")
_DISALLOWED_MODEL_SLUGS = frozenset({"human", "router", "unknown", "default"})
_FALLBACK_ROUTE_PREFIX = "ide-"

_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.Lock] = {}


def _lock_for_path(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[resolved] = lock
        return lock


def canonical_conversation_id(value: uuid.UUID | str | None) -> str | None:
    """Normalize a conversation UUID (dashed or hex) to canonical hyphenated form."""
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return str(value)
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return str(uuid.UUID(raw))
    except ValueError:
        return None


def provenance_dir() -> Path:
    """Return the directory holding runtime provenance sidecar files."""
    override = os.environ.get(PROVENANCE_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return DEFAULT_PROVENANCE_DIR


def provenance_file_path(conversation_id: uuid.UUID | str) -> Path:
    """Return the provenance JSON sidecar path for ``conversation_id``."""
    conv_id = canonical_conversation_id(conversation_id)
    if conv_id is None:
        conv_id = str(conversation_id).strip()
    return provenance_dir() / f"{conv_id}.json"


def extract_route_alias(configured_model: str | None) -> str | None:
    """Return the dynamic route alias (e.g. ``ide/auto``) if configured via one."""
    if not isinstance(configured_model, str):
        return None
    candidate = configured_model.strip().lower()
    if not candidate:
        return None
    if candidate.startswith("openai/"):
        candidate = candidate.removeprefix("openai/")
    if _ROUTE_ALIAS_RE.fullmatch(candidate):
        return candidate
    return None


def normalize_model_slug(raw: str | None) -> str | None:
    """Normalize a concrete model identifier to the locked v2 slug format.

    Strips leading ``openai/`` and ``infer-`` prefixes, lowercases, and rejects
    slashes, disallowed sentinel values (``human``, ``router``, ``unknown``,
    ``default``), and any string failing ``^[a-z0-9][a-z0-9._-]*$``.
    """
    if not isinstance(raw, str):
        return None
    slug = raw.strip().lower()
    if not slug:
        return None
    if slug.startswith("openai/"):
        slug = slug.removeprefix("openai/")
    if slug.startswith("infer-"):
        slug = slug.removeprefix("infer-")
    if "/" in slug:
        return None
    if slug in _DISALLOWED_MODEL_SLUGS:
        return None
    if not _MODEL_SLUG_RE.fullmatch(slug):
        return None
    return slug


def _is_route_fallback_slug(slug: str | None, route: str | None) -> bool:
    if not slug:
        return False
    if route and slug == route.replace("/", "-"):
        return True
    return slug == "ide-auto" or (
        slug.startswith(_FALLBACK_ROUTE_PREFIX)
        and _ROUTE_ALIAS_RE.fullmatch(slug.replace("-", "/", 1)) is not None
    )


def resolve_served_model(
    header_model: str | None,
    response_model: str | None,
    configured_model: str | None,
) -> tuple[str | None, str | None, bool]:
    """Resolve ``(route, served_model, is_concrete)`` for an LLM response.

    Precedence:
      1. ``X-Ide-Model`` response header (normalized concrete slug)
      2. ``resp.model`` (normalized concrete slug)
      3. ``configured_model`` (normalized concrete slug; aliases with ``/`` fail)
      4. Route fallback (``ide-auto`` or ``<route with / -> ->``) marked
         non-concrete so it never enters ``prior_models`` and is replaced as
         soon as a concrete model is observed.
    """
    route = extract_route_alias(configured_model)
    for raw in (header_model, response_model, configured_model):
        slug = normalize_model_slug(raw)
        if slug is not None:
            return route, slug, True
    if route is not None:
        return route, route.replace("/", "-"), False
    return None, "ide-auto", False


def _read_existing(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        pass
    return {}


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _clean_profile(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _clean_configured_model(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped or stripped.lower() in _DISALLOWED_MODEL_SLUGS:
        return None
    return stripped


def init_provenance_file(
    conversation_id: uuid.UUID | str,
    *,
    parent_conversation_id: uuid.UUID | str | None = None,
    agent_profile: str | None = None,
    configured_model: str | None = None,
) -> Path:
    """Create or refresh metadata in the conversation's provenance sidecar."""
    conv_id = canonical_conversation_id(conversation_id) or str(conversation_id)
    parent_id = canonical_conversation_id(parent_conversation_id)
    profile = _clean_profile(agent_profile)
    configured = _clean_configured_model(configured_model)
    path = provenance_file_path(conv_id)

    with _lock_for_path(path):
        existing = _read_existing(path)
        existing_configured = _clean_configured_model(existing.get("configured_model"))
        eff_configured = configured or existing_configured
        route = (
            extract_route_alias(eff_configured)
            if eff_configured is not None
            else existing.get("route")
        )
        prior_raw = existing.get("prior_models")
        prior_models = [
            slug
            for item in (prior_raw if isinstance(prior_raw, list) else [])
            if (slug := normalize_model_slug(item)) is not None
        ]
        served_existing = existing.get("served_model")
        served_model = (
            served_existing
            if isinstance(served_existing, str) and served_existing
            else None
        )
        payload: dict[str, Any] = {
            "harness": HARNESS_NAME,
            "conversation_id": conv_id,
            "parent_conversation_id": (
                parent_id
                if parent_id is not None
                else canonical_conversation_id(existing.get("parent_conversation_id"))
            ),
            "agent_profile": (
                profile
                if profile is not None
                else _clean_profile(existing.get("agent_profile"))
            ),
            "configured_model": eff_configured,
            "route": route if isinstance(route, str) and route else None,
            "served_model": served_model,
            "prior_models": prior_models,
        }
        _atomic_write_json(path, payload)
    return path


def update_provenance_file(
    conversation_id: uuid.UUID | str,
    *,
    parent_conversation_id: uuid.UUID | str | None = None,
    agent_profile: str | None = None,
    configured_model: str | None = None,
    header_model: str | None = None,
    response_model: str | None = None,
) -> dict[str, Any]:
    """Record an LLM response observation atomically into the sidecar JSON."""
    conv_id = canonical_conversation_id(conversation_id) or str(conversation_id)
    parent_id = canonical_conversation_id(parent_conversation_id)
    profile = _clean_profile(agent_profile)
    configured = _clean_configured_model(configured_model)
    path = provenance_file_path(conv_id)

    with _lock_for_path(path):
        existing = _read_existing(path)
        existing_configured = _clean_configured_model(existing.get("configured_model"))
        eff_configured = configured or existing_configured

        route, candidate_model, is_concrete = resolve_served_model(
            header_model=header_model,
            response_model=response_model,
            configured_model=eff_configured,
        )

        prev_served_raw = existing.get("served_model")
        prev_served = (
            prev_served_raw
            if isinstance(prev_served_raw, str) and prev_served_raw
            else None
        )
        prev_route = (
            existing.get("route") if isinstance(existing.get("route"), str) else None
        )
        prior_raw = existing.get("prior_models")
        prior_models: list[str] = []
        if isinstance(prior_raw, list):
            for item in prior_raw:
                slug = normalize_model_slug(item)
                if slug is not None and slug not in prior_models:
                    prior_models.append(slug)

        if is_concrete and candidate_model is not None:
            if (
                prev_served is not None
                and prev_served != candidate_model
                and not _is_route_fallback_slug(prev_served, prev_route)
            ):
                prev_norm = normalize_model_slug(prev_served)
                if prev_norm is not None and prev_norm not in prior_models:
                    prior_models.append(prev_norm)
            if candidate_model in prior_models:
                prior_models = [m for m in prior_models if m != candidate_model]
            served_model: str | None = candidate_model
        else:
            served_model = prev_served if prev_served is not None else candidate_model

        payload: dict[str, Any] = {
            "harness": HARNESS_NAME,
            "conversation_id": conv_id,
            "parent_conversation_id": (
                parent_id
                if parent_id is not None
                else canonical_conversation_id(existing.get("parent_conversation_id"))
            ),
            "agent_profile": (
                profile
                if profile is not None
                else _clean_profile(existing.get("agent_profile"))
            ),
            "configured_model": eff_configured,
            "route": route,
            "served_model": served_model,
            "prior_models": prior_models,
        }
        _atomic_write_json(path, payload)
        return payload


def provenance_metadata_from_tags(
    tags: Mapping[str, str] | None,
) -> tuple[str | None, str | None]:
    """Extract ``(parent_conversation_id, agent_profile)`` from state tags."""
    if not tags:
        return None, None
    parent_id = canonical_conversation_id(tags.get(PARENT_CONVERSATION_TAG_KEY))
    agent_profile = _clean_profile(tags.get(AGENT_PROFILE_TAG_KEY))
    return parent_id, agent_profile


def terminal_provenance_env(conv_state: ConversationState) -> dict[str, str]:
    """Build the static ``OH_*`` environment variables for a conversation shell."""
    conv_id = canonical_conversation_id(conv_state.id) or str(conv_state.id)
    parent_id, agent_profile = provenance_metadata_from_tags(conv_state.tags)
    env: dict[str, str] = {
        "OH_HARNESS": HARNESS_NAME,
        "OH_CONVERSATION_ID": conv_id,
        "OH_PROVENANCE_FILE": str(provenance_file_path(conv_id)),
    }
    if parent_id is not None:
        env["OH_PARENT_CONVERSATION_ID"] = parent_id
    if agent_profile is not None:
        env["OH_AGENT_PROFILE"] = agent_profile
    return env
