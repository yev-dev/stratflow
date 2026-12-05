"""Validated settings and YAML configuration shared by CLI, dashboard and APIs."""

import os
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal

from stratflow.utils.paths import load_home_environment, resolve_home_path

DetectorKind = Literal["statistical", "vector", "ml"]
VectorBackend = Literal["numpy", "qdrant"]
MLAlgorithm = Literal["isolation_forest", "lof"]
GapMethod = Literal[
    "forward_fill", "linear", "time", "rolling_median", "kalman", "random_forest", "proxy_direct", "proxy_scaled"
]
_SOURCE_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
# Editable source checkout and installed wheel share identical default settings.
DEFAULT_CONFIG_DIR = (_SOURCE_CONFIG_DIR if (_SOURCE_CONFIG_DIR / "base.yaml").is_file()
                      else Path(__file__).resolve().parent / "config")
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "base.yaml"
_SOURCE_LLM_CONFIG_DIR = Path(__file__).resolve().parents[2] / "llm_config"
DEFAULT_LLM_CONFIG_DIR = (_SOURCE_LLM_CONFIG_DIR if (_SOURCE_LLM_CONFIG_DIR / "agents.yaml").is_file()
                          else Path(__file__).resolve().parent / "llm_config")
PROFILES = ("dev", "data", "uat", "prod")


@dataclass(frozen=True)
class Settings:
    detector: DetectorKind = "statistical"
    vector_backend: VectorBackend = "numpy"
    ml_algorithm: MLAlgorithm = "isolation_forest"
    window_size: int = 30
    neighbors: int = 5
    contamination: float = 0.02
    train_fraction: float = 0.60
    calibration_fraction: float = 0.20
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    llm_enabled: bool = False
    llm_model: str = "ollama_chat/llama3.2"
    llm_api_base: str | None = "http://localhost:11434"
    llm_client_mode: Literal["standard", "single", "batched", "budgeted"] = "standard"
    llm_max_context_chars: int = 12000
    llm_batch_context_chars: int = 3000
    gap_fill_enabled: bool = False
    gap_method: GapMethod = "forward_fill"
    gap_allow_lookahead: bool = False
    vector_embedding_mode: Literal["numeric", "litellm"] = "numeric"
    embedding_model: str = "ollama/nomic-embed-text"
    embedding_api_base: str | None = "http://localhost:11434"

    def __post_init__(self) -> None:
        if self.detector not in {"statistical", "vector", "ml"}:
            raise ValueError(f"Unsupported detector: {self.detector}")
        if self.vector_backend not in {"numpy", "qdrant"}:
            raise ValueError(f"Unsupported vector backend: {self.vector_backend}")
        if self.ml_algorithm not in {"isolation_forest", "lof"}:
            raise ValueError(f"Unsupported ML algorithm: {self.ml_algorithm}")
        if self.window_size < 5:
            raise ValueError("window_size must be >= 5")
        if self.neighbors < 1:
            raise ValueError("neighbors must be >= 1")
        if not 0 < self.contamination < 0.5:
            raise ValueError("contamination must be between 0 and 0.5")
        if not 0 < self.train_fraction < 1 or not 0 < self.calibration_fraction < 1:
            raise ValueError("Split fractions must be between 0 and 1")
        if self.train_fraction + self.calibration_fraction >= 1:
            raise ValueError("Training and calibration must leave a monitoring segment")
        if self.llm_client_mode not in {"standard", "single", "batched", "budgeted"}:
            raise ValueError("Unknown LLM client mode")
        if self.llm_max_context_chars < 100 or self.llm_batch_context_chars < 100:
            raise ValueError("LLM context character limits must be >= 100")
        if self.llm_batch_context_chars > self.llm_max_context_chars:
            raise ValueError("Batch context limit cannot exceed maximum context")
        if self.gap_method not in GAP_METHODS:
            raise ValueError(f"Unsupported gap filling method: {self.gap_method}")
        if self.vector_embedding_mode not in {"numeric", "litellm"}:
            raise ValueError("Unsupported vector embedding mode")


GAP_METHODS: tuple[str, ...] = (
    "forward_fill", "linear", "time", "rolling_median", "kalman", "random_forest", "proxy_direct", "proxy_scaled"
)


@dataclass(frozen=True)
class LLMSettings:
    provider: Literal["ollama", "openai", "anthropic", "azure", "deepseek", "github", "custom"] = "ollama"
    model: str = "ollama_chat/llama3.2"
    api_base: str | None = "http://localhost:11434"
    # In-memory override; NEVER put actual tokens in YAML or log output.
    api_token: str | None = field(default=None, repr=False, compare=False)
    proxy_mode: Literal["none", "px"] = "none"
    px_local_url: str = "http://127.0.0.1:3128"
    px_upstream_proxy: str | None = None
    px_auto_start: bool = False
    # Three client types: standard (direct, no app call cap), batched, budgeted.
    # "single" remains a deprecated alias of "standard" for older notebooks.
    mode: Literal["standard", "single", "batched", "budgeted"] = "standard"
    default_mode: Literal["standard", "single", "batched", "budgeted"] = "standard"
    # provider -> LiteLLM model ID -> settings, merged from base/profile YAML.
    # Never store credentials here; api_token is request/env-scoped.
    forward_api_token: bool = False

    model_profiles: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    model_catalog: dict[str, list[str]] = field(default_factory=dict)
    enabled: bool = False
    timeout: int = 30
    max_tokens: int = 350
    max_context_chars: int = 12000
    batch_context_chars: int = 3000
    # Budgeted mode limits hosted-model calls; does not bypass provider quotas.
    budget_max_calls: int = 5
    budget_max_segments: int = 3
    budget_min_interval_seconds: float = 3.0
    budget_max_retries: int = 2
    budget_max_retry_wait_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.provider not in {"ollama", "openai", "anthropic", "azure", "deepseek", "github", "custom"}:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
        if self.proxy_mode not in {"none", "px"}:
            raise ValueError("Proxy mode must be none or px")
        if self.mode not in {"standard", "single", "batched", "budgeted"}:
            raise ValueError(f"Unsupported LLM client mode: {self.mode}")
        if self.default_mode not in {"standard", "single", "batched", "budgeted"}:
            raise ValueError(f"Unsupported default LLM mode: {self.default_mode}")
        self._validate_model_profiles()
        if self.timeout <= 0 or self.max_tokens <= 0:
            raise ValueError("LLM timeout and max_tokens must be positive")
        if not 100 <= self.batch_context_chars <= self.max_context_chars:
            raise ValueError("LLM context limits must be >=100 and batch <= max")
        if not 1 <= self.budget_max_calls <= 30:
            raise ValueError("budget_max_calls must be 1..30")
        if not 1 <= self.budget_max_segments <= self.budget_max_calls:
            raise ValueError("budget_max_segments must be within 1..budget_max_calls")
        if not 0 <= self.budget_min_interval_seconds <= 120:
            raise ValueError("budget_min_interval_seconds must be 0..120")
        if not 0 <= self.budget_max_retries <= 5:
            raise ValueError("budget_max_retries must be 0..5")
        if not 0 <= self.budget_max_retry_wait_seconds <= 300:
            raise ValueError("budget_max_retry_wait_seconds must be 0..300")


    def _validate_model_profiles(self) -> None:
        """Reject unknown options/secrets and malformed YAML before inference."""
        permitted = {
            "client_type", "forward_api_token", "timeout", "max_tokens",
            "max_context_chars", "batch_context_chars", "budget_max_calls",
            "budget_max_segments", "budget_min_interval_seconds",
            "budget_max_retries", "budget_max_retry_wait_seconds",
        }
        if not isinstance(self.model_profiles, dict):
            raise ValueError("llm.model_profiles must be a mapping")
        if not isinstance(self.model_catalog, dict):
            raise ValueError("llm.model_catalog must be a mapping")
        for provider, models in self.model_catalog.items():
            if provider not in {"ollama", "openai", "anthropic", "azure", "deepseek", "github", "custom"}:
                raise ValueError(f"Unknown provider in llm.model_catalog: {provider}")
            if not isinstance(models, list) or any(not isinstance(model, str) or not model.strip()
                                                   for model in models):
                raise ValueError(f"llm.model_catalog.{provider} must be a list of model IDs")
        for provider, model_map in self.model_profiles.items():
            if provider not in {"ollama", "openai", "anthropic", "azure", "deepseek", "github", "custom"}:
                raise ValueError(f"Unknown provider in llm.model_profiles: {provider}")
            if not isinstance(model_map, dict):
                raise ValueError(f"Model entries for {provider} must form a mapping")
            for model, overrides in model_map.items():
                if not isinstance(model, str) or not model or not isinstance(overrides, dict):
                    raise ValueError("Each model profile needs a model ID and settings mapping")
                unknown = set(overrides) - permitted
                if unknown:
                    raise ValueError(f"Unknown/unsafe model profile keys: {', '.join(sorted(unknown))}")
                if overrides.get("client_type", "standard") not in {"standard", "single", "batched", "budgeted"}:
                    raise ValueError(f"Invalid client_type for {provider}/{model}")
                # Validate a model's numerical options independently of other profiles.
                effective = {key: value for key, value in overrides.items() if key != "client_type"}
                if effective:
                    candidate = replace(self, **effective, model_profiles={})
                    del candidate
                if "forward_api_token" in overrides and not isinstance(overrides["forward_api_token"], bool):
                    raise ValueError(f"Invalid forward_api_token for {provider}/{model}: expected boolean")

    def for_model(self, provider: str | None = None, model: str | None = None) -> "LLMSettings":
        """Choose a registered model's client type and optional numeric limits.

        The profile dictionary is already deep-merged (base < environment).
        Unknown models use default_mode. Explicit callers can replace .mode
        afterward to override this selection for an individual request.
        """
        chosen_provider = provider or self.provider
        chosen_model = model or self.model
        by_provider = self.model_profiles.get(chosen_provider, {})
        overrides = by_provider.get(chosen_model, by_provider.get("*", {}))
        values = dict(overrides)
        chosen_type = values.pop("client_type", "standard")
        if chosen_type == "single":
            chosen_type = "standard"
        return replace(self, mode=chosen_type, **values)


@dataclass(frozen=True)
class EmbeddingSettings:
    provider: Literal["litellm"] = "litellm"
    model: str = "ollama/nomic-embed-text"
    model_catalog: dict[str, list[str]] = field(default_factory=dict)
    api_base: str | None = "http://localhost:11434"
    api_token: str | None = field(default=None, repr=False, compare=False)
    proxy_mode: Literal["none", "px"] = "none"
    px_local_url: str = "http://127.0.0.1:3128"
    px_upstream_proxy: str | None = None
    px_auto_start: bool = False
    credential_provider: str | None = None
    forward_api_token: bool | None = None
    batch_size: int = 16
    timeout: int = 60

    def __post_init__(self) -> None:
        if self.provider != "litellm":
            raise ValueError(f"Unsupported embedding provider: {self.provider}")
        if not isinstance(self.model_catalog, dict):
            raise ValueError("embedding.model_catalog must be a mapping")
        for provider, models in self.model_catalog.items():
            if provider not in {"ollama", "openai", "azure", "github", "custom"}:
                raise ValueError(f"Unknown provider in embedding.model_catalog: {provider}")
            if not isinstance(models, list) or any(not isinstance(model, str) or not model.strip()
                                                   for model in models):
                raise ValueError(f"embedding.model_catalog.{provider} must be a list of model IDs")
        if self.proxy_mode not in {"none", "px"}:
            raise ValueError("Proxy mode must be none or px")
        if self.batch_size < 1 or self.timeout < 1:
            raise ValueError("Embedding batch_size and timeout must be positive")


@dataclass(frozen=True)
class GapFillingSettings:
    enabled: bool = False
    method: GapMethod = "forward_fill"
    allow_lookahead: bool = False
    window: int = 10
    kalman_process_var: float = 1e-4
    kalman_measurement_var: float = 1e-2
    min_training_rows: int = 20

    def __post_init__(self) -> None:
        if self.method not in GAP_METHODS:
            raise ValueError(f"Unknown gap filling method: {self.method}")
        if self.window < 2 or self.min_training_rows < 5:
            raise ValueError("Gap filling window/min_training_rows too small")
        if self.kalman_process_var <= 0 or self.kalman_measurement_var <= 0:
            raise ValueError("Kalman variance parameters must be positive")


@dataclass(frozen=True)
class DatabaseSettings:
    backend: Literal["sqlite"] = "sqlite"
    sqlite_path: str = "data/stratflow.sqlite3"

    def __post_init__(self) -> None:
        if self.backend != "sqlite":
            raise ValueError(
                f"Database backend '{self.backend}' is not implemented; "
                "add a backend in db/factory.py"
            )
        if not self.sqlite_path:
            raise ValueError("sqlite_path cannot be empty")
        object.__setattr__(self, "sqlite_path", resolve_home_path(self.sqlite_path))


@dataclass(frozen=True)
class RAGSettings:
    """Local persistent document index and retrieval limits."""

    sqlite_path: str = "data/insights.sqlite3"
    top_k: int = 5
    chunk_size: int = 1100
    chunk_overlap: int = 150
    max_upload_mb: int = 15
    max_chunks_per_document: int = 1000
    # summary_first: one embedding per document, shortlist before searching passages.
    # full_scan: search passages from every eligible document (expensive on first run).
    retrieval_mode: Literal["summary_first", "full_scan"] = "summary_first"
    summary_top_n: int = 5
    # Full-text passages live in the configured second-stage vector store.
    # SQLite offers a zero-service local option; Qdrant can use a local path or URL.
    full_text_backend: Literal["sqlite", "qdrant"] = "sqlite"
    qdrant_url: str | None = None
    qdrant_api_key: str | None = field(default=None, repr=False)
    qdrant_path: str = "data/qdrant_documents"
    qdrant_collection_prefix: str = "stratflow_document_passages"

    def __post_init__(self) -> None:
        if self.top_k < 1 or self.chunk_size < 100:
            raise ValueError("RAG top_k must be positive and chunk_size >=100")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("RAG chunk overlap must be in [0,chunk_size)")
        if self.max_upload_mb < 1 or self.max_chunks_per_document < 1:
            raise ValueError("Invalid document ingestion limits")
        if self.retrieval_mode not in {"summary_first", "full_scan"}:
            raise ValueError("RAG retrieval mode must be summary_first or full_scan")
        if self.summary_top_n < 1:
            raise ValueError("summary_top_n must be positive")
        if self.full_text_backend not in {"sqlite", "qdrant"}:
            raise ValueError("Full-text backend must be sqlite or qdrant")
        if not self.qdrant_collection_prefix.replace("_", "").isalnum():
            raise ValueError("Invalid Qdrant collection prefix")
        object.__setattr__(self, "sqlite_path", resolve_home_path(self.sqlite_path))
        object.__setattr__(self, "qdrant_path", resolve_home_path(self.qdrant_path))


@dataclass(frozen=True)
class MarketDataSettings:
    """Default data source and limits for financial-market retrieval tools."""

    provider: str = "local"
    max_tickers: int = 12
    max_history_days: int = 3650
    default_interval: Literal["1d", "1wk", "1mo"] = "1d"

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("Market data provider is required")
        if not 1 <= self.max_tickers <= 100:
            raise ValueError("Market data max_tickers must be between 1 and 100")
        if self.max_history_days < 1:
            raise ValueError("Market data max_history_days must be positive")
        if self.default_interval not in {"1d", "1wk", "1mo"}:
            raise ValueError("Unsupported market data interval")


@dataclass(frozen=True)
class MonitoringSettings:
    """Research alert levels: calibrate on historical, instrument-specific data."""

    min_observations: int = 50
    psi_bins: int = 10
    psi_warning: float = 0.2
    ks_alpha: float = 0.01
    missing_rate_delta_warning: float = 0.03
    anomaly_rate_ratio_warning: float = 2.0
    embedding_centroid_shift_warning: float = 0.5

    def __post_init__(self) -> None:
        if self.min_observations < 10 or self.psi_bins < 3:
            raise ValueError("Monitoring needs >=10 observations and >=3 PSI bins")
        if self.psi_warning <= 0 or not 0 < self.ks_alpha < 1:
            raise ValueError("Invalid PSI warning or KS significance level")
        if not 0 <= self.missing_rate_delta_warning <= 1:
            raise ValueError("Missing-rate warning must be between 0 and 1")
        if self.anomaly_rate_ratio_warning <= 1:
            raise ValueError("Anomaly-rate multiplier must exceed 1")
        if self.embedding_centroid_shift_warning <= 0:
            raise ValueError("Embedding shift warning must be positive")


@dataclass(frozen=True)
class RLSettings:
    """Optional anomaly features for adaptive time-series reconstruction."""
    anomaly_method: str = "statistical"  # none / statistical / ml / vector / rag / proxy_rag
    policy_path: str = "data/rl_bandit_policy.json"
    retrospective: bool = False
    alpha: float = 0.25
    exploration: float = 0.30

    def __post_init__(self) -> None:
        if self.anomaly_method not in {"none", "statistical", "ml", "vector", "rag", "proxy_rag"}:
            raise ValueError("Unknown RL anomaly feature method")
        if self.alpha < 0 or not 0 <= self.exploration <= 1:
            raise ValueError("Invalid RL exploration/alpha")
        object.__setattr__(self, "policy_path", resolve_home_path(self.policy_path))


@dataclass(frozen=True)
class ConstructionSettings:
    """Feature flags for the shared time-series construction workflow.

    Numeric imputation and screening must work without an LLM or RAG.
    Explicit RAG or RL selection is only permitted when its flag is enabled.
    """

    rl_enabled: bool = True  # backwards-compatible in direct library calls
    anomaly_enabled: bool = True
    anomaly_method: str = "statistical"
    rag_anomaly_enabled: bool = True
    llm_context_enabled: bool = False
    react_enabled: bool = True
    max_agent_steps: int = 3
    default_agent_template: str = "construction_review"
    multi_series_join: Literal["outer", "inner"] = "outer"
    workflow_mode: Literal["deterministic", "llm", "rl"] = "deterministic"
    default_asset_class: str = "EQUITY"
    asset_quality_weights: dict[str, dict[str, float]] = field(default_factory=lambda: {
        "EQUITY": {"missing": .55, "stale": .20, "anomaly": .25},
        "FXSPOT": {"missing": .40, "stale": .35, "anomaly": .25},
        "CREDIT": {"missing": .50, "stale": .30, "anomaly": .20},
        "GOV_BONDS": {"missing": .45, "stale": .25, "anomaly": .30},
    })

    def __post_init__(self) -> None:
        if self.anomaly_method not in {"none", "statistical", "vector", "ml", "rag", "proxy_rag"}:
            raise ValueError("Unsupported construction anomaly method")
        if not 1 <= self.max_agent_steps <= 8:
            raise ValueError("max_agent_steps must be between 1 and 8")
        if not isinstance(self.asset_quality_weights, dict):
            raise ValueError("asset_quality_weights must be a dictionary")
        for asset, weights in self.asset_quality_weights.items():
            if asset not in {"EQUITY", "FXSPOT", "CREDIT", "GOV_BONDS"}:
                raise ValueError("Unknown asset in quality weights")
            if set(weights) != {"missing", "stale", "anomaly"} or any(
                 not 0 <= float(v) <= 1 for v in weights.values()) or abs(sum(weights.values())-1) > 1e-6:
                raise ValueError("Quality weights must be nonnegative and sum to 1")
        if self.workflow_mode not in {"deterministic", "llm", "rl"}:
            raise ValueError("construction.workflow_mode must be deterministic, llm or rl")
        if self.multi_series_join not in {"outer", "inner"}:
            raise ValueError("multi_series_join must be outer or inner")


@dataclass(frozen=True)
class AgentTemplateSettings:
    """Reusable prompt-template catalogue for any LLM-enabled workflow."""

    library_path: str = "llm_config/agent_templates.yaml"
    max_rendered_chars: int = 12000

    def __post_init__(self) -> None:
        if self.max_rendered_chars < 100:
            raise ValueError("max_rendered_chars must be >= 100")
        if not self.library_path.strip():
            raise ValueError("Agent template library path is required")




@dataclass(frozen=True)
class LoggingSettings:
    """Rotating runtime files; telemetry never includes raw prompts or price arrays."""

    enabled: bool = True
    directory: str = "logs"
    level: str = "INFO"
    max_bytes: int = 2_000_000
    backup_count: int = 5
    allow_app_log_download: bool = False

    def __post_init__(self) -> None:
        if self.level.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise ValueError("Invalid logging level")
        if self.max_bytes < 1024 or not 0 <= self.backup_count <= 20:
            raise ValueError("Invalid rotating log settings")
        object.__setattr__(self, "directory", resolve_home_path(self.directory))


@dataclass(frozen=True)
class DashboardSettings:
    """Horizontal dashboard tabs and shared model panel configuration."""

    default_tab: str = "Time-Series Construction"
    enabled_tabs: tuple[str, ...] = (
        "Time-Series Construction", "Research & Experimentation",
        "Model Evaluation", "Anomaly Detection", "Document Intelligence", "Tools",
    )
    tab_visibility: dict[str, bool] = field(default_factory=dict)
    show_llm_sanity_check: bool = True
    sanity_max_tokens: int = 80

    def __post_init__(self) -> None:
        if isinstance(self.enabled_tabs, list):
            object.__setattr__(self, "enabled_tabs", tuple(self.enabled_tabs))
        available = {
            "Time-Series Construction", "Research & Experimentation",
            "Model Evaluation", "Anomaly Detection", "Document Intelligence",
            "Agents & workflows", "Tools", "Tools and diagnostics",
        }
        if not self.enabled_tabs or len(set(self.enabled_tabs)) != len(self.enabled_tabs):
            raise ValueError("dashboard.enabled_tabs must be nonempty and unique")
        if any(tab not in available for tab in self.enabled_tabs):
            raise ValueError("Unknown dashboard.enabled_tabs entry")
        if self.default_tab not in self.enabled_tabs:
            raise ValueError("dashboard.default_tab must be enabled")
        if not isinstance(self.tab_visibility, dict) or any(
            k not in available or not isinstance(v, bool) for k, v in self.tab_visibility.items()
        ):
            raise ValueError("dashboard.tab_visibility requires known tab names and booleans")
        visible = tuple(t for t in self.enabled_tabs if self.tab_visibility.get(t, True))
        if not visible:
            raise ValueError("At least one dashboard tab must be visible")
        object.__setattr__(self, "enabled_tabs", visible)
        if self.default_tab not in visible:
            object.__setattr__(self, "default_tab", visible[0])
        if not 10 <= self.sanity_max_tokens <= 256:
            raise ValueError("dashboard.sanity_max_tokens must be 10..256")


@dataclass(frozen=True)
class ToolsSettings:
    """Local developer tools; remote Jupyter launch is never permitted."""
    jupyter_launch_enabled: bool = False
    jupyter_root: str = ""
    jupyter_port: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.jupyter_launch_enabled, bool):
            raise ValueError("tools.jupyter_launch_enabled must be boolean")
        if not isinstance(self.jupyter_port, int) or not 0 <= self.jupyter_port <= 65535:
            raise ValueError("tools.jupyter_port must be 0 or a valid TCP port")


@dataclass(frozen=True)
class AppConfig:
    anomaly: Settings = Settings()
    llm: LLMSettings = LLMSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    gap_filling: GapFillingSettings = GapFillingSettings()
    database: DatabaseSettings = field(default_factory=DatabaseSettings)
    monitoring: MonitoringSettings = MonitoringSettings()
    rag: RAGSettings = field(default_factory=RAGSettings)
    market_data: MarketDataSettings = field(default_factory=MarketDataSettings)
    rl: RLSettings = field(default_factory=RLSettings)
    construction: ConstructionSettings = field(default_factory=ConstructionSettings)
    agent_templates: AgentTemplateSettings = field(default_factory=AgentTemplateSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)
    dashboard: DashboardSettings = field(default_factory=DashboardSettings)
    tools: ToolsSettings = field(default_factory=ToolsSettings)
    profile: str = "dev"


def _section(data: dict, name: str, klass):
    part = data.get(name, {})
    if not isinstance(part, dict):
        raise TypeError(f"YAML section '{name}' must be a mapping")
    allowed = {field.name for field in fields(klass)}
    unknown = set(part) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in {name}: {', '.join(sorted(unknown))}")
    return klass(**part)


def _read_yaml(path: Path, *, missing_ok: bool = False) -> dict:
    import yaml
    if not path.is_file():
        if missing_ok:
            return {}
        raise FileNotFoundError(f"Configuration not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Configuration must be a YAML mapping: {path}")
    return raw


def _merge(left: dict, right: dict) -> dict:
    result = dict(left)
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_app_config(path: str | Path | None = None, *, profile: str | None = None) -> AppConfig:
    """Merge base -> selected profile -> optional override; env file is loaded first.

    Precedence: CLI arguments > explicit configuration > profile > base > class defaults.
    STRATFLOW_PROFILE and STRATFLOW_CONFIG can be specified in ~/stratflow/.env.
    """
    load_home_environment()
    selected = profile or os.getenv("STRATFLOW_PROFILE", "dev")
    if selected not in PROFILES:
        raise ValueError(f"Unknown profile {selected!r}; use one of {PROFILES}")
    raw = _merge(
        _read_yaml(DEFAULT_CONFIG_PATH, missing_ok=True),
        _read_yaml(DEFAULT_CONFIG_DIR / f"{selected}.yaml", missing_ok=True),
    )
    explicit = path or os.getenv("STRATFLOW_CONFIG")
    if explicit:
        raw = _merge(raw, _read_yaml(Path(explicit).expanduser()))
    env_overrides = {
        "llm": {
            "provider": "STRATFLOW_LLM_PROVIDER",
            "model": "STRATFLOW_LLM_MODEL",
            "api_base": "STRATFLOW_LLM_API_BASE",
        },
        "embedding": {
            "model": "STRATFLOW_EMBEDDING_MODEL",
            "api_base": "STRATFLOW_EMBEDDING_API_BASE",
        },
        "market_data": {
            "provider": "STRATFLOW_MARKET_DATA_PROVIDER",
        },
    }
    # Px configuration can be overridden by environment variables without
    # placing credentials in YAML. Secret tokens are resolved per request.
    px_env = {
        "px_local_url": "STRATFLOW_PX_LOCAL_URL",
        "px_upstream_proxy": "STRATFLOW_PX_UPSTREAM_PROXY",
    }
    for key, env_name in px_env.items():
        if os.getenv(env_name):
            raw.setdefault("llm", {})[key] = os.environ[env_name]
            raw.setdefault("embedding", {})[key] = os.environ[env_name]
    if os.getenv("STRATFLOW_PX_AUTO_START"):
        enabled = os.environ["STRATFLOW_PX_AUTO_START"].lower() in {"yes", "true", "1"}
        raw.setdefault("llm", {})["px_auto_start"] = enabled
        raw.setdefault("embedding", {})["px_auto_start"] = enabled
    for section, keys in env_overrides.items():
        for field_name, variable in keys.items():
            if variable in os.environ:
                raw.setdefault(section, {})[field_name] = os.environ[variable] or None
    # Remote document-vector credentials are runtime-only, never put in YAML.
    qdrant_key = os.getenv("STRATFLOW_QDRANT_API_KEY") or os.getenv("QDRANT_API_KEY")
    if qdrant_key:
        raw.setdefault("rag", {})["qdrant_api_key"] = qdrant_key
    if os.getenv("STRATFLOW_RAG_QDRANT_URL"):
        raw.setdefault("rag", {})["qdrant_url"] = os.environ["STRATFLOW_RAG_QDRANT_URL"]
    unknown = set(raw) - {"anomaly", "llm", "embedding", "gap_filling", "database",
                          "monitoring", "rag", "market_data", "rl", "construction", "agent_templates", "logging", "dashboard", "tools"}
    if unknown:
        raise ValueError(f"Unknown YAML sections: {', '.join(sorted(unknown))}")
    configured_llm = _section(raw, "llm", LLMSettings)
    configured_llm = configured_llm.for_model()
    return AppConfig(
        anomaly=_section(raw, "anomaly", Settings),
        llm=configured_llm,
        embedding=_section(raw, "embedding", EmbeddingSettings),
        gap_filling=_section(raw, "gap_filling", GapFillingSettings),
        database=_section(raw, "database", DatabaseSettings),
        monitoring=_section(raw, "monitoring", MonitoringSettings),
        rag=_section(raw, "rag", RAGSettings),
        market_data=_section(raw, "market_data", MarketDataSettings),
        rl=_section(raw, "rl", RLSettings),
        construction=_section(raw, "construction", ConstructionSettings),
        agent_templates=_section(raw, "agent_templates", AgentTemplateSettings),
        logging=_section(raw, "logging", LoggingSettings),
        dashboard=_section(raw, "dashboard", DashboardSettings),
        tools=_section(raw, "tools", ToolsSettings),
        profile=selected,
    )

