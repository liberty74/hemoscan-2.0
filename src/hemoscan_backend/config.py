"""Backend settings, resolved once from the environment or `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# src/hemoscan_backend/config.py -> src/hemoscan_backend -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Every backend process reads its configuration through this object."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="HEMOSCAN_",
        extra="ignore",
    )

    deployment_mode: Literal["development", "production"] = "development"

    @model_validator(mode="after")
    def reject_development_credentials_in_production(self) -> "Settings":
        if self.deployment_mode != "production":
            return self
        if (
            len(self.jwt_secret) < 32
            or "change-me" in self.jwt_secret.lower()
            or "CHANGE_ME" in self.jwt_secret
        ):
            raise ValueError("Production requires a strong, non-default JWT secret.")
        if "hemoscan_dev_password" in self.database_url:
            raise ValueError("Production cannot use the development database password.")
        if (
            not self.s3_secret_key
            or self.s3_secret_key == "hemoscan_dev_password"
            or "CHANGE_ME" in self.s3_secret_key
        ):
            raise ValueError("Production requires a non-default object-store secret.")
        if not self.s3_server_side_encryption:
            raise ValueError("Production requires encrypted object storage.")
        if self.allow_mfa_self_reset:
            raise ValueError("Production cannot enable password-only MFA self-reset.")
        return self

    # --- Infrastructure ---
    database_url: str = Field(
        default="postgresql+psycopg://hemoscan:hemoscan_dev_password@localhost:5432/hemoscan"
    )
    redis_url: str = Field(default="redis://localhost:6379/0")

    s3_endpoint_url: str = Field(default="http://localhost:9000")
    s3_access_key: str = Field(default="hemoscan")
    s3_secret_key: str = Field(default="hemoscan_dev_password")
    s3_bucket: str = Field(default="hemovault")
    s3_region: str = Field(default="us-east-1")
    # SSE-S3 encryption at rest. Disable only for a store that cannot serve
    # the header; never as a convenience.
    s3_server_side_encryption: bool = Field(default=True)

    # --- Security ---
    jwt_secret: str = Field(default="change-me-development-only-do-not-use-in-a-pilot")
    jwt_algorithm: str = Field(default="HS256")
    access_token_minutes: int = Field(default=30, ge=1, le=1440)
    refresh_token_days: int = Field(default=7, ge=1, le=90)
    cors_origins: str = Field(
        default=(
            "http://localhost:3000,http://localhost:5173,"
            "https://hemoscan-labos.onrender.com"
        )
    )

    @property
    def cors_allowed_origins(self) -> list[str]:
        """Exact browser origins allowed to call the API."""

        return [
            origin.strip().rstrip("/")
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    # Lets a user who knows their password drop their own MFA enrolment and
    # start over from the QR screen. Off everywhere by default and it must
    # stay that way: with it on, a stolen password alone is enough to replace
    # the second factor, which is the same as having none. It exists so a
    # developer who loses the secret on a local machine is not locked out for
    # good — a real deployment recovers with a recovery code or an admin.
    allow_mfa_self_reset: bool = Field(default=False)

    # --- Brute-force protection (audit S02) ---
    login_max_failures_per_account: int = Field(default=5, ge=1, le=100)
    login_max_failures_per_ip: int = Field(default=30, ge=1, le=10_000)
    mfa_max_failures_per_user: int = Field(default=5, ge=1, le=100)
    login_failure_window_seconds: int = Field(default=900, ge=10, le=86_400)
    login_lockout_seconds: int = Field(default=900, ge=10, le=86_400)

    # --- Virtual council (Stage 6) ---
    #
    # The council reads a sealed Case Bundle and writes prose about it. It
    # never produces a model fact: with no key configured the whole feature is
    # simply off and every other stage behaves exactly as before.
    # The production example uses cloud models through a local Ollama gateway.
    # Provider credentials alone must not authorize sending medical facts.
    council_production_enabled: bool = Field(default=False)
    anthropic_api_key: str = Field(default="")
    openai_api_key: str = Field(default="")
    google_api_key: str = Field(default="")
    #: Local (or Ollama Cloud) models. No key: nothing is billed and, for a
    #: local model, nothing leaves the machine.
    ollama_base_url: str = Field(default="http://localhost:11434/v1")

    # Three tiers, split by what code can verify rather than by price.
    #
    # `light` runs the agents whose work is counting: they report how many
    # cells were found and whether that is enough to say anything. Every figure
    # they write is checked against the fact table, so the failure mode of a
    # small model here is a duller sentence, not a wrong one.
    #
    # `specialist` runs the agents that weigh evidence in prose — where the
    # stacks disagreed, what a small denominator does to the formula. Also
    # checked figure by figure, but there is more judgement between the facts.
    #
    # `critical` is different in kind. The safety reviewer catches what code
    # cannot, and the report is the text a clinician actually reads. Those stay
    # on the strongest model available.
    council_light_provider: str = Field(default="ollama")
    council_light_model: str = Field(default="phi4-mini")
    council_specialist_provider: str = Field(default="openai")
    council_specialist_model: str = Field(default="gpt-5-nano")
    council_critical_provider: str = Field(default="google")
    council_critical_model: str = Field(default="gemini-3.1-pro-preview")

    #: Effort spent per agent. Ignored by providers that do not expose it.
    council_effort: str = Field(default="high")
    #: Hard ceiling per agent call, so one runaway answer cannot bill forever.
    #:
    #: On a reasoning model this budget covers thinking *and* the answer, so a
    #: tight value gets spent on thinking and truncates the reply — which is
    #: how the Report Agent, writing two reports plus three lists, first hit
    #: it. Raising the ceiling costs nothing on its own: only tokens actually
    #: generated are billed.
    council_max_tokens: int = Field(default=6000, ge=256, le=64000)
    #: Practical output budgets by job. The global value above remains the
    #: absolute ceiling, while these stop a compact JSON opinion from spending
    #: thousands of tokens on hidden reasoning.
    council_agent_max_tokens: int = Field(default=1800, ge=256, le=12000)
    council_safety_max_tokens: int = Field(default=1600, ge=256, le=12000)
    council_report_max_tokens: int = Field(default=3000, ge=512, le=16000)
    council_ask_max_tokens: int = Field(default=2000, ge=256, le=12000)
    #: Maximum wall-clock wait for one provider request. SDK retries are
    #: disabled in the adapters, so a stalled cloud model cannot hold the
    #: council open for several minutes without a bounded outcome.
    council_request_timeout_seconds: float = Field(default=60.0, ge=10.0, le=180.0)
    #: Specialist roles remain separate LLM calls, but independent calls may
    #: run at the same time. Safety and Report always run afterwards.
    council_parallel_agents: int = Field(default=6, ge=1, le=8)
    #: Ollama Cloud may queue or starve the third simultaneous request to the
    #: same large model. Limit each provider/model pair while still allowing
    #: different models to work side by side.
    council_parallel_per_model: int = Field(default=2, ge=1, le=4)

    #: Providers that authenticate with nothing. Kept as a set rather than a
    #: special case in three places, so adding a fifth provider is one edit.
    KEYLESS_PROVIDERS: ClassVar[frozenset[str]] = frozenset({"ollama"})

    def council_key(self, provider: str) -> str:
        return {
            "anthropic": self.anthropic_api_key,
            "openai": self.openai_api_key,
            "google": self.google_api_key,
        }.get(provider, "")

    def council_provider_ready(self, provider: str) -> bool:
        return provider in self.KEYLESS_PROVIDERS or bool(
            self.council_key(provider).strip()
        )

    @property
    def council_tier_providers(self) -> tuple[str, ...]:
        """Every provider a run will need, in tier order.

        Derived rather than listed, so adding a tier does not leave the
        readiness check and the "which key is missing" message behind.
        """
        return (
            self.council_light_provider,
            self.council_specialist_provider,
            self.council_critical_provider,
        )

    @property
    def council_enabled(self) -> bool:
        """Every tier needs a usable key — a half-configured council is worse.

        Running specialists while the safety reviewer is unreachable would
        produce opinions that never got the review they claim to have had.
        """
        if self.deployment_mode == "production" and not self.council_production_enabled:
            return False
        return all(
            self.council_provider_ready(provider)
            for provider in self.council_tier_providers
        )

    # --- Inference worker ---
    pytorch_device: str = Field(default="cuda:0")
    keras_device: str = Field(default="cpu")
    worker_batch_size: int = Field(default=32, ge=1, le=256)
    detector_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    match_iou: float = Field(default=0.5, ge=0.0, le=1.0)
    worker_poll_seconds: float = Field(default=2.0, ge=0.1, le=60.0)

    # --- Microscope watch folder (Stage 8) ---
    #
    # Off unless a path is set. The watcher runs as its own process, never
    # inside the API: a folder scan that blocks is not allowed to take the
    # clinician's interface with it.
    watch_folder_path: str = Field(default="")
    watch_folder_poll_seconds: float = Field(default=5.0, ge=0.5, le=600.0)
    #: A file is only read once its size and mtime have been unchanged for this
    #: long. A microscope writing a 20 MB TIFF over a network share is visible
    #: in the directory long before it is complete, and importing half an image
    #: produces a case built on a truncated smear.
    watch_folder_stable_seconds: float = Field(default=3.0, ge=0.0, le=120.0)
    #: The account new cases are attributed to. It must exist and must hold
    #: `case:create` — the watcher goes through the same intake and the same
    #: permission check as the upload form, never around them.
    watch_folder_user_email: str = Field(default="")
    #: Where the watcher remembers what it has already reported on. Kept
    #: outside the watched directory: the folder belongs to the microscope and
    #: this process never writes into it.
    watch_folder_journal_path: str = Field(default="")

    # --- ESP32-CAM direct capture ---
    # The address is server-side configuration rather than a URL supplied by
    # the browser, so this endpoint cannot become a generic URL fetcher.
    esp32_camera_capture_url: str = Field(default="")
    esp32_camera_timeout_seconds: float = Field(default=10.0, ge=1.0, le=60.0)
    #: Where a camera may be (audit S04). The defaults are the usual lab and
    #: ESP32 access-point networks; 172.16.0.0/12 (Docker, where the database,
    #: Redis and object storage live) and 169.254.0.0/16 (cloud metadata) are
    #: left out on purpose. Comma-separated CIDRs and ports.
    camera_allowed_networks: str = Field(default="192.168.0.0/16,10.0.0.0/8")
    camera_allowed_ports: str = Field(default="80,81,443,8080")

    # --- Panic Room notifications (plan §8) ---
    #
    # Off unless enabled on purpose: nothing leaves the server until a
    # laboratory configures a channel. A message carries the case ID, the
    # alert code and a link — never a patient pseudonym, a sample ID or an
    # image, because a Telegram chat or a mailbox is outside HemoVault.
    # Runs as its own process (`python -m hemoscan_backend.notifier`).
    notify_enabled: bool = Field(default=False)
    #: One notifier serves one laboratory. A shared deployment runs one per
    #: tenant, so one lab's alerts can never land in another lab's chat.
    notify_tenant_id: str = Field(default="")
    #: Base address of the web app for the link in a message, e.g.
    #: https://lab.example.kz — the Panic Room path is appended.
    notify_app_url: str = Field(default="")
    notify_telegram_bot_token: str = Field(default="")
    #: Comma-separated chat IDs. The shift hears first; escalation goes to the
    #: second list (or repeats to the shift when it is empty).
    notify_telegram_chat_ids: str = Field(default="")
    notify_telegram_escalation_chat_ids: str = Field(default="")
    notify_smtp_host: str = Field(default="")
    notify_smtp_port: int = Field(default=587, ge=1, le=65535)
    notify_smtp_user: str = Field(default="")
    notify_smtp_password: str = Field(default="")
    notify_smtp_starttls: bool = Field(default=True)
    notify_email_from: str = Field(default="")
    notify_email_to: str = Field(default="")
    notify_email_escalation_to: str = Field(default="")
    #: A critical alert nobody has acknowledged escalates once per interval.
    notify_escalate_after_minutes: int = Field(default=15, ge=1, le=1440)
    notify_max_escalations: int = Field(default=2, ge=0, le=10)
    #: Yellow alerts too (first notice only, never escalated).
    notify_warnings: bool = Field(default=False)
    #: Alerts older than this are left to the Panic Room screen: turning the
    #: notifier on must not flood the chat with last month's backlog.
    notify_max_age_hours: int = Field(default=24, ge=1, le=720)
    notify_poll_seconds: float = Field(default=30.0, ge=1.0, le=3600.0)

    @staticmethod
    def _split_list(value: str) -> list[str]:
        return [item.strip() for item in value.split(",") if item.strip()]

    @property
    def notify_telegram_shift(self) -> list[str]:
        return self._split_list(self.notify_telegram_chat_ids)

    @property
    def notify_telegram_escalation(self) -> list[str]:
        return self._split_list(self.notify_telegram_escalation_chat_ids)

    @property
    def notify_email_shift(self) -> list[str]:
        return self._split_list(self.notify_email_to)

    @property
    def notify_email_escalation(self) -> list[str]:
        return self._split_list(self.notify_email_escalation_to)

    @property
    def watch_folder_dir(self) -> Path | None:
        return Path(self.watch_folder_path) if self.watch_folder_path.strip() else None

    @property
    def watch_folder_journal(self) -> Path:
        if self.watch_folder_journal_path.strip():
            return Path(self.watch_folder_journal_path)
        return self.project_root / "data" / "interim" / "watch_folder_journal.json"

    # --- Uploads ---
    max_upload_mb: int = Field(default=64, ge=1, le=512)
    allowed_upload_types: tuple[str, ...] = ("image/jpeg", "image/png", "image/tiff")

    # --- Tenancy ---
    default_tenant: str = Field(default="LAB-RESEARCH")

    # --- Paths into the existing ML project ---
    project_root: Path = Field(default=PROJECT_ROOT)

    @property
    def model_registry_path(self) -> Path:
        return self.project_root / "configs" / "model_registry.json"

    @property
    def deployment_policy_path(self) -> Path:
        return self.project_root / "configs" / "ml_deployment_policy.json"

    @property
    def uploads_dir(self) -> Path:
        """Local landing zone for uploaded smears before the worker reads them.

        The worker needs a real filesystem path: the Twin Brain pipeline opens
        the image with OpenCV and hashes the bytes on disk. Objects are also
        mirrored to S3 as the durable copy.
        """
        return self.project_root / "data" / "uploads"

    @property
    def twin_brain_output_root(self) -> Path:
        return self.project_root / "reports" / "twin_brain"

    @property
    def case_bundle_output_root(self) -> Path:
        return self.project_root / "reports" / "case_bundles"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
