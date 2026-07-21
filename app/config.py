"""Application configuration loaded from environment variables.

Uses ``pydantic-settings`` so that no secrets, URLs, or file paths are
hardcoded. Values are read from the process environment and an optional
``.env`` file. A cached accessor (:func:`get_settings`) exposes a single
shared instance for dependency injection.
"""

import re
from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed application settings.

    All fields map to environment variables (case-insensitive). See
    ``.env.example`` for the full list of supported variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "LedgerLens"
    app_env: str = "development"
    app_debug: bool = True
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/v1"

    # Database
    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/ledgerlens",
        description="SQLAlchemy async database URL (psycopg driver).",
    )

    # Uploads
    upload_directory: str = "uploads"
    max_upload_size_mb: int = 50
    upload_chunk_size_bytes: int = 1024 * 1024

    # PDF parsing / text extraction
    pdf_max_pages: int = Field(default=500, ge=1, le=10000)
    header_region_ratio: float = Field(default=0.12, ge=0.0, le=0.5)
    footer_region_ratio: float = Field(default=0.12, ge=0.0, le=0.5)
    repeated_block_min_page_ratio: float = Field(default=0.50, ge=0.0, le=1.0)
    min_heading_font_ratio: float = Field(default=1.15, ge=1.0, le=3.0)
    max_heading_length: int = Field(default=160, ge=10, le=1000)
    min_paragraph_length: int = Field(default=20, ge=1, le=1000)

    # Embeddings
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536
    embedding_batch_size: int = Field(default=64, ge=1, le=2048)
    embedding_request_timeout_seconds: float = Field(default=30.0, gt=0.0)
    embedding_max_retries: int = Field(default=3, ge=0, le=10)
    embedding_retry_base_delay_seconds: float = Field(default=0.0, ge=0.0)
    embedding_index_type: str = "ivfflat"
    embedding_index_lists: int = Field(default=100, ge=1)

    # LLM
    llm_provider: str = "openai"
    llm_model: str = "gpt-4.1-mini"
    openai_api_key: str = ""

    # Chunking
    chunk_target_tokens: int = Field(default=250, gt=0)
    chunk_overlap_tokens: int = Field(default=40, ge=0)
    chunk_max_tokens: int = Field(default=400, gt=0)
    chunk_min_tokens: int = Field(default=30, gt=0)
    # Tokenizer selection. "regex_word" is a deterministic, offline default;
    # "tiktoken" may be enabled later if the package is installed.
    chunk_tokenizer: str = "regex_word"
    chunk_tokenizer_encoding: str = "cl100k_base"

    # Table extraction
    table_min_rows: int = Field(default=2, gt=0)
    table_min_columns: int = Field(default=2, gt=0)
    table_min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    table_enable_camelot: bool = True
    table_try_lattice: bool = True
    table_try_stream: bool = True
    table_max_tables_per_page: int = Field(default=20, gt=0)
    table_max_rows: int = Field(default=500, gt=0)
    table_max_columns: int = Field(default=50, gt=0)
    table_continuation_header_similarity: float = Field(default=0.80, ge=0.0, le=1.0)
    table_duplicate_bbox_tolerance: float = Field(default=5.0, ge=0.0)

    # Table summarization
    table_summary_max_attempts: int = Field(default=3, ge=1, le=10)
    table_summary_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    table_summary_max_output_tokens: int = Field(default=512, gt=0)
    table_summary_max_rows_in_prompt: int = Field(default=50, gt=0)

    # Search weights
    semantic_search_weight: float = 0.60
    keyword_search_weight: float = 0.40
    search_top_k_text: int = 10
    search_top_k_tables: int = 5
    rerank_top_k: int = 8

    # Semantic search
    search_default_limit: int = Field(default=10, ge=1)
    search_max_limit: int = Field(default=50, ge=1)
    search_max_query_length: int = Field(default=1000, ge=1)

    # Keyword (lexical full-text) search
    keyword_search_language: str = "english"
    keyword_search_max_query_length: int = Field(default=500, ge=1)
    keyword_search_default_limit: int = Field(default=10, ge=1)
    keyword_search_max_limit: int = Field(default=100, ge=1)
    keyword_search_prefix_matching: bool = True
    keyword_search_exact_match_bonus: float = Field(default=0.20, ge=0.0, le=1.0)
    keyword_search_phrase_match_bonus: float = Field(default=0.15, ge=0.0, le=1.0)
    keyword_search_numeric_match_bonus: float = Field(default=0.20, ge=0.0, le=1.0)
    keyword_search_year_match_bonus: float = Field(default=0.15, ge=0.0, le=1.0)
    keyword_search_title_match_bonus: float = Field(default=0.10, ge=0.0, le=1.0)

    # Hybrid search
    hybrid_semantic_weight: float = Field(default=0.60, ge=0.0)
    hybrid_keyword_weight: float = Field(default=0.40, ge=0.0)
    hybrid_candidate_multiplier: int = Field(default=3, ge=1)
    hybrid_max_candidates_per_source: int = Field(default=100, gt=0)
    hybrid_score_normalization: str = "min_max"
    hybrid_enable_result_balancing: bool = True
    hybrid_min_text_results: int = Field(default=1, ge=0)
    hybrid_min_table_results: int = Field(default=1, ge=0)
    hybrid_both_match_bonus: float = Field(default=0.00, ge=0.0, le=1.0)
    hybrid_search_max_query_length: int = Field(default=500, ge=1)
    hybrid_search_default_limit: int = Field(default=10, ge=1)
    hybrid_search_max_limit: int = Field(default=100, ge=1)

    # Re-ranking (query classification + deterministic re-ranking)
    rerank_search_max_query_length: int = Field(default=500, ge=1)
    rerank_search_default_limit: int = Field(default=10, ge=1)
    rerank_search_max_limit: int = Field(default=100, ge=1)
    rerank_candidate_multiplier: int = Field(default=3, ge=1)
    rerank_max_candidates: int = Field(default=100, gt=0)
    rerank_hybrid_base_weight: float = Field(default=0.65, gt=0.0)
    rerank_exact_year_bonus: float = Field(default=0.10, ge=0.0, le=1.0)
    rerank_financial_term_bonus: float = Field(default=0.10, ge=0.0, le=1.0)
    rerank_numeric_table_bonus: float = Field(default=0.15, ge=0.0, le=1.0)
    rerank_section_match_bonus: float = Field(default=0.05, ge=0.0, le=1.0)
    rerank_title_match_bonus: float = Field(default=0.05, ge=0.0, le=1.0)
    rerank_result_type_bonus: float = Field(default=0.10, ge=0.0, le=1.0)
    rerank_page_proximity_bonus: float = Field(default=0.05, ge=0.0, le=1.0)

    # Question answering (grounded answer generation)
    question_max_length: int = Field(default=2000, ge=1)
    answer_retrieval_top_k: int = Field(default=8, ge=1)
    answer_max_retrieval_top_k: int = Field(default=20, ge=1)
    answer_context_max_tokens: int = Field(default=6000, gt=0)
    answer_reserved_output_tokens: int = Field(default=1200, gt=0)
    answer_max_evidence_items: int = Field(default=10, ge=1)
    answer_max_table_rows: int = Field(default=100, ge=1)
    answer_max_cell_length: int = Field(default=500, ge=1)
    answer_provider: str = "openai"
    answer_model: str = "gpt-4.1-mini"
    answer_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    answer_max_output_tokens: int = Field(default=1200, gt=0)
    answer_request_timeout_seconds: float = Field(default=60.0, gt=0.0)
    answer_max_retries: int = Field(default=2, ge=0)

    # Application version and documentation
    app_version: str = "1.0.0"
    log_format: str = "text"
    docs_enabled: bool = True

    # CORS
    cors_enabled: bool = False
    cors_allowed_origins: str = ""
    cors_allow_credentials: bool = False
    cors_allowed_methods: str = "GET,POST,OPTIONS"
    cors_allowed_headers: str = "Authorization,Content-Type,X-Request-ID,X-API-Key"

    # Trusted hosts
    trusted_hosts: str = "localhost,127.0.0.1,testserver"

    # Authentication
    auth_enabled: bool = False
    api_key_header_name: str = "X-API-Key"
    api_keys: str = ""

    # Rate limiting (in-memory, per-process)
    rate_limit_enabled: bool = False
    rate_limit_requests: int = Field(default=60, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)

    # Request handling
    request_id_header: str = "X-Request-ID"
    max_request_id_length: int = Field(default=128, ge=1)
    max_request_body_mb: int = Field(default=60, ge=1)

    # Database pooling
    database_pool_size: int = Field(default=10, ge=1)
    database_max_overflow: int = Field(default=20, ge=0)
    database_pool_timeout_seconds: int = Field(default=30, ge=1)
    database_pool_recycle_seconds: int = Field(default=1800, ge=1)
    database_echo: bool = False

    # Health / lifecycle
    health_database_timeout_seconds: float = Field(default=3.0, gt=0.0)
    shutdown_timeout_seconds: int = Field(default=30, ge=1)
    expected_migration_revision: str = "0008"

    @property
    def max_upload_size_bytes(self) -> int:
        """Return the maximum upload size expressed in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def max_request_body_bytes(self) -> int:
        """Return the maximum non-file request body size in bytes."""
        return self.max_request_body_mb * 1024 * 1024

    @property
    def is_production(self) -> bool:
        """Return whether the application is running in production."""
        return self.app_env.lower() == "production"

    @property
    def api_key_set(self) -> frozenset[str]:
        """Return the configured API keys as a set (trimmed, non-empty)."""
        return frozenset(key.strip() for key in self.api_keys.split(",") if key.strip())

    @property
    def trusted_hosts_list(self) -> list[str]:
        """Return the configured trusted hosts (trimmed, non-empty)."""
        return [host.strip() for host in self.trusted_hosts.split(",") if host.strip()]

    @property
    def cors_origins_list(self) -> list[str]:
        """Return the configured CORS origins (trimmed, non-empty)."""
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]

    @property
    def cors_methods_list(self) -> list[str]:
        """Return the configured CORS methods (trimmed, non-empty)."""
        return [m.strip() for m in self.cors_allowed_methods.split(",") if m.strip()]

    @property
    def cors_headers_list(self) -> list[str]:
        """Return the configured CORS headers (trimmed, non-empty)."""
        return [h.strip() for h in self.cors_allowed_headers.split(",") if h.strip()]

    @property
    def effective_hybrid_weights(self) -> tuple[float, float]:
        """Return ``(semantic, keyword)`` weights normalized to sum to 1.0."""
        total = self.hybrid_semantic_weight + self.hybrid_keyword_weight
        return (self.hybrid_semantic_weight / total, self.hybrid_keyword_weight / total)

    @model_validator(mode="after")
    def _validate_chunking(self) -> "Settings":
        """Ensure the chunking size configuration is internally consistent."""
        if self.chunk_max_tokens < self.chunk_target_tokens:
            raise ValueError(
                "chunk_max_tokens must be greater than or equal to chunk_target_tokens"
            )
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError("chunk_overlap_tokens must be less than chunk_target_tokens")
        if self.chunk_min_tokens > self.chunk_target_tokens:
            raise ValueError("chunk_min_tokens must be less than or equal to chunk_target_tokens")
        return self

    @model_validator(mode="after")
    def _validate_tables(self) -> "Settings":
        """Ensure the table-extraction configuration is internally consistent."""
        if self.table_max_rows < self.table_min_rows:
            raise ValueError("table_max_rows must be greater than or equal to table_min_rows")
        if self.table_max_columns < self.table_min_columns:
            raise ValueError("table_max_columns must be greater than or equal to table_min_columns")
        return self

    @model_validator(mode="after")
    def _validate_embeddings_and_search(self) -> "Settings":
        """Ensure embedding and search configuration is internally consistent."""
        if self.search_default_limit > self.search_max_limit:
            raise ValueError("search_default_limit must be less than or equal to search_max_limit")
        return self

    @model_validator(mode="after")
    def _validate_keyword_search(self) -> "Settings":
        """Ensure keyword-search configuration is internally consistent."""
        if self.keyword_search_default_limit > self.keyword_search_max_limit:
            raise ValueError(
                "keyword_search_default_limit must be less than or equal to "
                "keyword_search_max_limit"
            )
        if not re.fullmatch(r"[a-z_]+", self.keyword_search_language):
            raise ValueError(
                "keyword_search_language must contain only lowercase letters and underscores"
            )
        return self

    @model_validator(mode="after")
    def _validate_hybrid_search(self) -> "Settings":
        """Ensure hybrid-search configuration is internally consistent."""
        if self.hybrid_semantic_weight + self.hybrid_keyword_weight <= 0:
            raise ValueError(
                "at least one of hybrid_semantic_weight or hybrid_keyword_weight "
                "must be greater than 0"
            )
        if self.hybrid_score_normalization not in {"min_max", "rank"}:
            raise ValueError("hybrid_score_normalization must be one of: min_max, rank")
        if self.hybrid_search_default_limit > self.hybrid_search_max_limit:
            raise ValueError(
                "hybrid_search_default_limit must be less than or equal to hybrid_search_max_limit"
            )
        return self

    @model_validator(mode="after")
    def _validate_reranking(self) -> "Settings":
        """Ensure re-ranking configuration is internally consistent."""
        if self.rerank_search_default_limit > self.rerank_search_max_limit:
            raise ValueError(
                "rerank_search_default_limit must be less than or equal to rerank_search_max_limit"
            )
        return self

    @model_validator(mode="after")
    def _validate_question_answering(self) -> "Settings":
        """Ensure question-answering configuration is internally consistent."""
        if self.answer_retrieval_top_k > self.answer_max_retrieval_top_k:
            raise ValueError(
                "answer_retrieval_top_k must be less than or equal to answer_max_retrieval_top_k"
            )
        if self.answer_reserved_output_tokens >= self.answer_context_max_tokens:
            raise ValueError(
                "answer_reserved_output_tokens must be less than answer_context_max_tokens"
            )
        return self

    @model_validator(mode="after")
    def _validate_production_readiness(self) -> "Settings":
        """Ensure security and deployment configuration is internally consistent."""
        if self.app_env.lower() not in {"development", "test", "production"}:
            raise ValueError("app_env must be one of: development, test, production")
        if self.log_format.lower() not in {"text", "json"}:
            raise ValueError("log_format must be one of: text, json")

        if self.is_production and self.app_debug:
            raise ValueError("app_debug must be disabled in production")
        if self.is_production and not self.trusted_hosts_list:
            raise ValueError("trusted_hosts must be configured in production")
        if self.is_production and "*" in self.trusted_hosts_list:
            raise ValueError("trusted_hosts must not use a wildcard in production")

        if self.auth_enabled and not self.api_key_set:
            raise ValueError("api_keys must be configured when auth_enabled is true")

        if self.cors_enabled and self.cors_allow_credentials and "*" in self.cors_origins_list:
            raise ValueError("cors_allow_credentials cannot be combined with a wildcard origin")
        return self

    def __repr__(self) -> str:  # pragma: no cover - defensive, avoids leaking secrets
        return f"Settings(app_env={self.app_env!r}, app_version={self.app_version!r})"

    __str__ = __repr__


@lru_cache
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance.

    The cache ensures configuration is parsed only once per process while
    remaining overridable in tests via ``get_settings.cache_clear()``.
    """
    return Settings()
