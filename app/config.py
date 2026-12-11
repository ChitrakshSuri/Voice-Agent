"""Application settings, loaded from environment variables / the .env file."""
from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Provider secrets. SecretStr hides the value in repr()/logs.
    # Empty defaults so Phase 1 (echo only) runs without any keys.
    deepgram_api_key: SecretStr = SecretStr("")
    anthropic_api_key: SecretStr = SecretStr("")
    cartesia_api_key: SecretStr = SecretStr("")
    smallest_api_key: SecretStr = SecretStr("")

    log_level: str = "INFO"
    ws_idle_timeout_s: float = 30.0

    # --- VAD (Silero, CPU) ---
    vad_enabled: bool = True
    vad_model_path: str = "models/silero_vad.onnx"  # downloaded at Docker build time
    vad_activation_threshold: float = 0.5  # probability needed to START counting speech
    vad_deactivation_threshold: float = 0.35  # lower bar to KEEP counting (hysteresis)
    vad_min_speech_ms: float = 150  # ignore blips shorter than this
    vad_min_silence_ms: float = 500  # end-of-turn silence
    vad_barge_in_min_speech_ms: float = 300  # speech length that counts as an interruption (longer = fewer false ones)
    vad_preroll_ms: float = 300  # audio kept from before speech_start
    vad_slow_inference_ms: float = 10.0  # warn if one chunk takes longer than this
    vad_inference_in_thread: bool = False  # True: run ONNX in a worker thread (many sessions)

    # --- STT (Deepgram live, Nova-3) ---
    stt_enabled: bool = True  # also needs DEEPGRAM_API_KEY and the VAD model
    deepgram_url: str = "wss://api.deepgram.com/v1/listen"
    deepgram_model: str = "nova-3"
    # "multi" = Nova-3 code-switching (best for Hinglish). Or a single language: en, en-IN, hi ...
    deepgram_language: str = "multi"
    deepgram_language_hints: str = "en,hi"  # comma-separated; only used when language is "multi"
    deepgram_endpointing_ms: int = 300  # Deepgram's own pause detection (docs suggest 100 for multi)
    deepgram_utterance_end_ms: int = 1000  # 0 = off; Deepgram minimum is 1000
    deepgram_smart_format: bool = True
    stt_gating: bool = False  # True: send audio only from speech_start (+pre-roll) to speech_end (+tail); needs tuning
    stt_gate_tail_ms: float = 200
    stt_buffer_max_s: float = 10.0  # audio kept while (re)connecting; oldest dropped beyond this
    stt_max_reconnects: int = 5
    turn_stt_timeout_ms: float = 1500  # max wait for the final transcript after end of speech
    log_transcripts: bool = True  # transcripts are personal data: set false in production

    # --- LLM (Anthropic Claude, streaming) ---
    llm_enabled: bool = True  # also needs ANTHROPIC_API_KEY and STT
    llm_model: str = "claude-haiku-5-5"  # fastest current model (per Anthropic's models overview)
    llm_max_tokens: int = 300
    llm_first_token_timeout_s: float = 8.0
    llm_max_retries: int = 2  # after the first attempt, only before the first token
    llm_effort: str = "low"  # output_config.effort ("" = omit)
    # Haiku 5.5 thinks by default (slower first word): "disabled" is accepted there. Other models
    # may reject it: use "adaptive" or "omit" if you switch LLM_MODEL.
    llm_thinking: Literal["disabled", "adaptive", "omit"] = "disabled"
    llm_system_prompt_path: str = "prompts/voice_system.txt"  # per-tenant prompt later
    llm_history_token_budget: int = 3000  # recent turns kept (system prompt is always kept on top)
    llm_max_calls_per_session: int = 50  # 0 = unlimited
    first_chunk_min_words: int = 6  # first chunk may end at a comma once it has this many words
    max_chunk_chars: int = 200  # safety valve: flush at the last space if no punctuation by here
    llm_fallback_text: str = "Sorry, I had trouble with that. Could you say it again?"

    # --- TTS (Smallest AI Lightning, streaming WebSocket) ---
    tts_enabled: bool = True  # also needs SMALLEST_API_KEY and the LLM stage
    tts_provider: Literal["smallest"] = "smallest"  # Cartesia / Sarvam Bulbul can be added later
    smallest_tts_url: str = "wss://api.smallest.ai/waves/v1/tts/live"
    tts_model: str = "lightning_v3.1_pro"  # lightning_v3.1 was retired 2026-11-30
    tts_voice_id: str = "kaustubh"  # Indian-accent male voice; speaks Hindi + English
    tts_sample_rate: Literal[8000, 16000, 24000, 44100] = 24000  # Hz. 22050 is rejected by Smallest
    tts_language: str = ""  # "" = omit (Smallest then speaks English + Hindi code-switching); or en / hi ...
    tts_speed: float = 1.0
    tts_max_chars_per_session: int = 20000  # TTS is billed per character; 0 = unlimited
    tts_first_audio_timeout_s: float = 6.0  # no audio this long after the text was sent = TTS failed
    tts_max_reconnects: int = 5

    # --- Conversation state machine (Phase 8) ---
    barge_in_enabled: bool = True  # user speech over the agent interrupts it. False: speech while SPEAKING is ignored
    barge_in_browser_hint: bool = True  # the browser may report loud mic audio while it plays, to cut playback instantly
    interrupt_clear_timeout_ms: float = 300  # INTERRUPTED -> LISTENING at most this long after the audio was cleared
    thinking_timeout_s: float = 15.0  # no first audio this long after the turn ended -> spoken fallback line
    speaking_margin_ms: float = 3000  # SPEAKING ends at most this long after the estimated end of the audio sent
    playback_settle_ms: float = 120  # wait this long after "all played" before leaving SPEAKING (late frames)
    listening_idle_log_s: float = 60  # log (once) when LISTENING has gone this long without speech
    stage_max_restarts: int = 3  # a crashed pipeline loop is restarted this many times, then given up

    # --- Observability (Phase 10) ---
    metrics_enabled: bool = True  # /metrics and the debug API
    debug_endpoints_enabled: bool = True  # /api/debug/* (the dashboard); turn this off in production
    metrics_db_path: str = "data/metrics.db"  # "" = no SQLite persistence
    metrics_retention_days: float = 30  # older rows are deleted (0 = keep forever)
    metrics_db_queue_max: int = 1000  # finished turns waiting to be written; beyond this they are dropped and counted
    metrics_recent_turns: int = 500  # kept in memory for the dashboard and percentiles
    turn_queue_max: int = 32  # bounded pipeline queues (a full queue drops + counts instead of growing)
    chunk_queue_max: int = 512
    assistant_caption_interval_ms: int = 50  # live assistant captions are coalesced to at most one per interval (the final one is never skipped); 0 = every delta
    watchdog_interval_s: float = 2.0  # stuck-stage detection; 0 = off
    max_state_age_s: float = 120  # THINKING / SPEAKING / INTERRUPTED longer than this is forced back to LISTENING

    # --- Personal Knowledge Engine ---
    knowledge_enabled: bool = True  # needs DATABASE_URL; without it (or without the database) the agent behaves as before
    database_url: str = ""  # postgresql://user:pass@host:5432/db (needs the pgvector extension)
    knowledge_db_schema: str = ""  # optional PostgreSQL schema for the knowledge tables (tests use a throwaway one)
    knowledge_owner_name: str = "Chitraksh"  # who the portfolio assistant talks about
    visitor_require_verified: bool = True  # visitors only ever see records that are public AND verified (the owner approved them); False restores "public, not outdated"
    knowledge_admin_token: SecretStr = SecretStr("")  # required for /api/knowledge/ingest and private reads; empty = disabled
    knowledge_data_dir: str = "knowledge/data"  # *.toml seed files + documents ingested by `python -m app.knowledge.cli seed`
    knowledge_private_dir: str = "knowledge/private"  # *.toml here are seeded too and are git-ignored (contact details)
    github_username: str = "ChitrakshSuri"  # whose PUBLIC repositories `github-sync` indexes
    github_token: SecretStr = SecretStr("")  # optional; raises the API limit from 60 to 5000 requests/hour. Server-side only.
    github_exclude_repos: str = ""  # comma-separated repository names never synced (also: `cli github-exclude NAME`)
    github_include_forks: bool = False  # forks are someone else's work: skipped unless you opt in
    github_fetch_docs: bool = True  # besides the README: ARCHITECTURE.md, DESIGN.md and docs/*.md (up to 5 files)
    github_api_url: str = "https://api.github.com"
    github_raw_url: str = "https://raw.githubusercontent.com"  # README/docs are read here (no REST quota); "" = use the REST API for everything
    agent_impl: Literal["langgraph", "custom"] = "langgraph"  # orchestrator: LangGraph StateGraph, or the previous hand-written loop (rollback path)
    agent_preretrieve: Literal["off", "voice", "all"] = "off"  # run the deterministic retrieval node before the first model call (saves a tool round trip)
    agent_model_quick: str = ""  # empty = LLM_MODEL (Claude Haiku)
    agent_model_balanced: str = "claude-sonnet-5-5"
    agent_model_deep: str = "claude-opus-5-5"
    agent_max_tokens: int = 1500  # text answers; thinking tokens count against it, so keep headroom for balanced/deep
    agent_default_mode: Literal["quick", "balanced", "deep"] = "balanced"  # HTTP /ask when the caller does not choose
    voice_agent_mode: Literal["quick", "balanced", "deep"] = "quick"  # voice needs the first word fast
    agent_voice_enabled: bool = True  # voice turns run through the agent runtime (tools) when knowledge + Claude are configured
    agent_voice_max_tokens: int = 300
    agent_max_iterations: int = 4  # model<->tool round trips before the model must answer without tools
    agent_max_tool_calls: int = 6  # per answer, across all iterations
    agent_tool_timeout_s: float = 5.0
    agent_first_token_timeout_s: float = 20.0  # Sonnet/Opus can be slower than Haiku; voice (quick) uses LLM_FIRST_TOKEN_TIMEOUT_S
    agent_fallback_enabled: bool = True  # on a provider failure of balanced/deep, answer with quick and SAY SO in the metadata
    agent_quick_thinking: Literal["disabled", "adaptive", "between_tools", "omit"] = "disabled"
    agent_quick_effort: str = "low"
    agent_balanced_thinking: Literal["disabled", "adaptive", "between_tools", "omit"] = "between_tools"  # Sonnet 5.5 rejects "disabled" (HTTP 400); omitting it makes the model think first (slow, and it can use up max_tokens)
    agent_balanced_effort: str = "medium"
    agent_deep_thinking: Literal["disabled", "adaptive", "between_tools", "omit"] = "adaptive"
    agent_deep_effort: str = "high"
    agent_max_concurrent_quick: int = 20  # simultaneous runs per mode; a full mode answers 429 instead of queueing (cost guard)
    agent_max_concurrent_balanced: int = 10
    agent_max_concurrent_deep: int = 3
    agent_events_to_browser: bool = True  # send sanitized `agent_event` messages over the voice WebSocket (the current UI ignores them)
    knowledge_top_k: int = 5
    rate_limit_per_minute: int = 60  # anonymous API calls per client per minute (/ask and /search have their own, lower limits)
    rate_limit_ask_per_minute: int = 10
    # --- public deployment: origins, per-IP quotas and cost budgets (all enforced on the server; the browser UI only displays them) ---
    allowed_origins: str = ""  # comma-separated extra browser origins for /ws (the page's own host is always allowed). Empty + no Origin header (non-browser client) is allowed
    ws_max_sessions_per_ip: int = 2  # simultaneous voice sessions per client; 0 = unlimited
    visitor_max_session_s: float = 0  # voice call length for anonymous visitors (e.g. 180); 0 = max_session_s
    budget_enabled: bool = True  # per-IP daily quotas and the global daily cost budget below (the admin token is exempt)
    quota_ask_quick_per_day: int = 80  # answers per client per UTC day, per thinking mode (Deep is deliberately stricter)
    quota_ask_balanced_per_day: int = 40
    quota_ask_deep_per_day: int = 8
    quota_voice_sessions_per_day: int = 8
    budget_global_daily_usd: float = 5.0  # estimated spend per UTC day across ALL visitors; when reached, new answers and calls are refused until 00:00 UTC. 0 = unlimited
    budget_cost_quick_usd: float = 0.004  # ESTIMATED cost charged per answer (the real bill comes from the provider: also set a spend limit there)
    budget_cost_balanced_usd: float = 0.03
    budget_cost_deep_usd: float = 0.12
    budget_cost_voice_session_usd: float = 0.20  # charged when a voice call starts (STT + TTS + a few quick answers)
    owner_linkedin_url: str = "https://www.linkedin.com/in/chitrakshsuri"  # stale spellings of the owner's LinkedIn in retrieved text are rewritten to this
    trust_proxy_headers: bool = False  # True only behind a proxy you control: the client is then X-Forwarded-For's first hop
    knowledge_retrieval_timeout_s: float = 1.5  # voice: give up on retrieval after this long and answer without it
    embedding_provider: Literal["hash", "onnx", "openai", "huggingface", "cloudflare"] = "onnx"  # onnx = local bge-small (default); hash = offline test baseline; openai = any /embeddings API
    embedding_model_dir: str = "models/bge-small-en-v1.5"
    embedding_dim: int = 384  # must equal the vector(384) column
    # Hosted Hugging Face inference (EMBEDDING_PROVIDER=huggingface): BAAI/bge-m3, 1024 dimensions (set EMBEDDING_DIM=1024). Nothing runs locally.
    # Cloudflare Workers AI (EMBEDDING_PROVIDER=cloudflare): @cf/baai/bge-m3, 1024 dimensions (set EMBEDDING_DIM=1024). Hosted; nothing runs locally.
    cloudflare_account_id: str = ""
    cloudflare_api_token: SecretStr = SecretStr("")  # never logged or returned
    cloudflare_embedding_model: str = "@cf/baai/bge-m3"
    cf_batch_size: int = 32
    cf_concurrency: int = 4
    cf_timeout_s: float = 30.0
    cf_max_retries: int = 5
    cf_backoff_s: float = 1.0
    hf_token: SecretStr = SecretStr("")  # never logged or returned
    hf_embedding_model: str = "BAAI/bge-m3"
    hf_embedding_endpoint_url: str = ""  # a dedicated Inference Endpoint (preferred for production)
    hf_embedding_provider: str = ""  # or an Inference Provider that serves the model as feature-extraction (deepinfra, parasail); one of the two is required
    hf_batch_size: int = 32
    hf_concurrency: int = 4
    hf_timeout_s: float = 30.0
    hf_max_retries: int = 5
    hf_backoff_s: float = 1.0
    embedding_model: str = "text-embedding-3-small"
    embedding_api_url: str = "https://api.openai.com/v1"
    embedding_api_key: SecretStr = SecretStr("")

    # Echo the user's mic audio back (Phase 1 debugging aid). The same player now plays the agent's voice.
    echo_enabled: bool = False

    # --- Safety limits (a forgotten browser tab must not burn credits) ---
    max_session_s: float = 1800  # 30 min; 0 = unlimited
    stt_max_audio_s: float = 900  # seconds of audio sent to STT per session; 0 = unlimited


@lru_cache
def get_settings() -> Settings:
    return Settings()
