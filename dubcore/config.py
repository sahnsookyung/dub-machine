from __future__ import annotations

from functools import lru_cache
from ipaddress import ip_address
from pathlib import Path
from secrets import token_urlsafe
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, PrivateAttr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _is_loopback_host(value: str) -> bool:
    if value.casefold() in {"localhost", "tauri.localhost"}:
        return True
    try:
        return ip_address(value).is_loopback
    except ValueError:
        return False


class Settings(BaseSettings):
    """Runtime settings for the local application and worker."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="DUB_", extra="ignore")

    data_root: Path = Path("projects")
    database_path: Path = Path("projects/dub-machine.sqlite3")
    model_manifest: Path = Path("models/manifest.lock.json")
    model_backend: Literal["demo", "local"] = "demo"
    offline: bool = True
    mlx_python: Path = Path(".venv-mlx/bin/python")
    vc_python: Path = Path(".venv-vc/bin/python")
    moss_python: Path = Path(".venv-moss/bin/python")
    evaluation_python: Path = Path(".venv-eval/bin/python")
    diarization_python: Path = Path(".venv-diarization/bin/python")
    comet_python: Path = Path(".venv-comet/bin/python")
    translategemma_python: Path = Path(".venv-translategemma/bin/python")
    persistent_workers: bool = True
    max_worker_memory_gb: float = Field(default=42.0, gt=1, le=512)
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    job_poll_seconds: float = Field(default=0.5, ge=0.05, le=30)
    job_lease_seconds: float = Field(default=60, ge=15, le=600)
    max_job_attempts: int = Field(default=2, ge=1, le=5)
    max_queued_jobs: int = Field(default=100, ge=1, le=10_000)
    stage_timeout_seconds: int = Field(default=1800, ge=10, le=21600)
    max_clip_seconds: float = Field(default=15.0, ge=1, le=120)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    tauri_origins: str = "tauri://localhost,http://tauri.localhost"
    require_api_token: bool = True
    api_token: str | None = None
    api_token_file: Path | None = None
    allowed_input_roots: str = ""
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    _session_approved_input_paths: set[Path] = PrivateAttr(default_factory=set)

    @field_validator(
        "data_root",
        "database_path",
        "model_manifest",
        "mlx_python",
        "vc_python",
        "moss_python",
        "evaluation_python",
        "diarization_python",
        "comet_python",
        "translategemma_python",
        "api_token_file",
        mode="before",
    )
    @classmethod
    def expand_path(cls, value: str | Path | None) -> Path | None:
        return Path(value).expanduser() if value is not None else None

    @field_validator("api_host")
    @classmethod
    def loopback_api_host(cls, value: str) -> str:
        candidate = value.strip()
        if not _is_loopback_host(candidate) or candidate.casefold() == "tauri.localhost":
            raise ValueError("api_host must be a loopback address or localhost")
        return candidate

    @field_validator("cors_origins", "tauri_origins")
    @classmethod
    def exact_local_origins(cls, value: str) -> str:
        for origin in (item.strip() for item in value.split(",")):
            if not origin:
                continue
            parsed = urlsplit(origin)
            try:
                port = parsed.port
            except ValueError as exc:
                raise ValueError(f"invalid CORS origin: {origin}") from exc
            local_http = (
                parsed.scheme in {"http", "https"}
                and parsed.hostname is not None
                and _is_loopback_host(parsed.hostname)
            )
            tauri = parsed.scheme == "tauri" and parsed.hostname == "localhost" and port is None
            if (
                not (local_http or tauri)
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("CORS origins must be exact loopback browser or Tauri origins")
        return value

    def prepare(self) -> None:
        self.data_root = self.data_root.resolve()
        self.database_path = self.database_path.resolve()
        self.model_manifest = self.model_manifest.resolve()
        self.mlx_python = self.mlx_python.resolve()
        self.vc_python = self.vc_python.resolve()
        self.moss_python = self.moss_python.resolve()
        self.evaluation_python = self.evaluation_python.resolve()
        self.diarization_python = self.diarization_python.resolve()
        self.comet_python = self.comet_python.resolve()
        self.translategemma_python = self.translategemma_python.resolve()
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        if self.require_api_token and not self.api_token:
            self.api_token = token_urlsafe(32)
        if self.require_api_token and self.api_token_file is not None:
            token_file = self.api_token_file.resolve()
            token_file.parent.mkdir(parents=True, exist_ok=True)
            token_file.write_text(self.api_token or "", encoding="utf-8")
            token_file.chmod(0o600)
            self.api_token_file = token_file

    @property
    def cors_origin_list(self) -> list[str]:
        values = f"{self.cors_origins},{self.tauri_origins}"
        return [origin.strip() for origin in values.split(",") if origin.strip()]

    @property
    def allowed_input_root_list(self) -> list[Path]:
        return [
            Path(value.strip()).expanduser().resolve()
            for value in self.allowed_input_roots.split(",")
            if value.strip()
        ]

    def authorize_input_path(self, candidate: Path) -> Path:
        resolved = candidate.expanduser().resolve(strict=True)
        if not resolved.is_file():
            raise ValueError("input path must identify a regular file")
        self._session_approved_input_paths.add(resolved)
        return resolved

    @property
    def session_approved_input_paths(self) -> set[Path]:
        return set(self._session_approved_input_paths)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.prepare()
    return settings
