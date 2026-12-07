"""Application settings, loaded from environment variables / the .env file."""
from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Provider secrets. SecretStr hides the value in repr()/logs.
    # Empty defaults so Phase 1 (echo only) runs without any keys.
    deepgram_api_key: SecretStr = SecretStr("")
    anthropic_api_key: SecretStr = SecretStr("")
    cartesia_api_key: SecretStr = SecretStr("")

    log_level: str = "INFO"
    ws_idle_timeout_s: float = 30.0

    # --- VAD (Silero, CPU) ---
    vad_enabled: bool = True
    vad_model_path: str = "models/silero_vad.onnx"  # downloaded at Docker build time
    vad_activation_threshold: float = 0.5  # probability needed to START counting speech
    vad_deactivation_threshold: float = 0.35  # lower bar to KEEP counting (hysteresis)
    vad_min_speech_ms: float = 150  # ignore blips shorter than this
    vad_min_silence_ms: float = 500  # end-of-turn silence
    vad_barge_in_min_speech_ms: float = 200  # speech length that counts as an interruption
    vad_preroll_ms: float = 300  # audio kept from before speech_start
    vad_slow_inference_ms: float = 10.0  # warn if one chunk takes longer than this
    vad_inference_in_thread: bool = False  # True: run ONNX in a worker thread (many sessions)


@lru_cache
def get_settings() -> Settings:
    return Settings()
