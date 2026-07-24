from __future__ import annotations

import hmac
from pathlib import Path

from dubcore.config import Settings


def validate_input_path(settings: Settings, candidate: Path) -> Path:
    resolved = candidate.expanduser().resolve(strict=True)
    roots = [settings.data_root, *settings.allowed_input_root_list]
    approved_exact = settings.session_approved_input_paths
    if resolved not in approved_exact and not any(resolved.is_relative_to(root) for root in roots):
        raise PermissionError("input path is outside the configured allowed roots")
    if not resolved.is_file():
        raise ValueError("input path must identify a regular file")
    return resolved


def valid_bearer_token(settings: Settings, authorization: str | None) -> bool:
    if not settings.require_api_token:
        return True
    scheme, separator, value = (authorization or "").partition(" ")
    if separator != " " or scheme.casefold() != "bearer" or not settings.api_token:
        return False
    return hmac.compare_digest(value, settings.api_token)
