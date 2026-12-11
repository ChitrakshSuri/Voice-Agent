"""WebSocket protocol.

Binary frames  -> always raw audio.
Text frames    -> always a JSON control message, defined below.
"""
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter


class Ping(BaseModel):
    type: Literal["ping"] = "ping"


class Pong(BaseModel):
    type: Literal["pong"] = "pong"


class State(BaseModel):
    """Server tells the browser what the agent is doing (used for the UI)."""
    type: Literal["state"] = "state"
    state: Literal["idle", "listening", "thinking", "speaking", "interrupted"]


class Transcript(BaseModel):
    type: Literal["transcript"] = "transcript"
    text: str
    final: bool  # False = interim (may still change), True = settled
    role: Literal["user", "assistant"] = "user"


class AssistantTranscript(Transcript):
    """An assistant caption. Adds which turn / answer the text belongs to (the same ids the audio frames and clear_audio carry),
    so a client can tell captions of different answers apart. User captions keep their original shape."""
    role: Literal["user", "assistant"] = "assistant"
    turn_id: str | None = None
    generation_id: int | None = None


class Error(BaseModel):
    """Something the user should know about (provider down, limit reached)."""
    type: Literal["error"] = "error"
    code: str
    message: str


class Vad(BaseModel):
    """Server tells the browser whether it currently hears the user speaking."""
    type: Literal["vad"] = "vad"
    speaking: bool


class ClearAudio(BaseModel):
    """Server tells the browser to drop queued playback audio (barge-in).
    `generation_id`: the response being cancelled. The browser rejects every later chunk of that generation
    (or older) so a delayed frame can never play."""
    type: Literal["clear_audio"] = "clear_audio"
    generation_id: int | None = None


class AudioFormat(BaseModel):
    """Server tells the browser what the binary audio frames it will receive are (set the player)."""
    type: Literal["audio_format"] = "audio_format"
    sample_rate: int
    encoding: Literal["pcm_s16le"] = "pcm_s16le"
    channels: int = 1


class AudioReceived(BaseModel):
    """Browser -> server: the first audio chunk of a generation reached the browser (and was accepted)."""
    type: Literal["audio_received"] = "audio_received"
    generation_id: int | None = None
    rtt_ms: float | None = Field(default=None, ge=0, le=60_000)


class PlaybackStarted(BaseModel):
    """Browser -> server: the player's queue just became non-empty (audio is audible).
    `receive_to_start_ms` is measured inside the browser (first chunk received -> audio scheduled)."""
    type: Literal["playback_started"] = "playback_started"
    generation_id: int | None = None
    receive_to_start_ms: float | None = Field(default=None, ge=0, le=60_000)
    audible_in_ms: float | None = Field(default=None, ge=0, le=60_000)  # sound starts this long after this message was sent
    rtt_ms: float | None = Field(default=None, ge=0, le=60_000)
    stale_dropped: int | None = Field(default=None, ge=0)  # cumulative count of chunks the browser rejected


class PlaybackEnded(BaseModel):
    """Browser -> server: the player's queue just stopped. reason: drained (played to the end) or flushed
    (cleared by clear_audio or a local barge-in). `played_ms` is how much audio of that generation was played."""
    type: Literal["playback_ended"] = "playback_ended"
    generation_id: int | None = None
    reason: Literal["drained", "flushed"] | None = None
    played_ms: float | None = Field(default=None, ge=0, le=3_600_000)
    rtt_ms: float | None = Field(default=None, ge=0, le=60_000)
    stale_dropped: int | None = Field(default=None, ge=0)


class BargeInHint(BaseModel):
    """Browser -> server: the mic heard the user speaking over the agent's playback (and cut playback locally)."""
    type: Literal["barge_in_hint"] = "barge_in_hint"
    generation_id: int | None = None
    played_ms: float | None = Field(default=None, ge=0, le=3_600_000)  # audio of that generation actually played


class Features(BaseModel):
    """Server -> browser: what this session supports (sent once, after audio_format)."""
    type: Literal["features"] = "features"
    barge_in: bool
    browser_hint: bool = False
    generation_header: bool = False  # every binary audio frame starts with a 4-byte little-endian generation id
    max_session_s: float | None = None  # how long this call may last (the UI shows the time left); None = no limit announced
    mode: Literal["quick", "balanced", "deep"] | None = None  # the thinking mode answers use right now


class Interrupted(BaseModel):
    """Server -> browser: the agent's last answer was cut off; `heard` is the part the user probably heard."""
    type: Literal["interrupted"] = "interrupted"
    heard: str
    generation_id: int | None = None


class SetMode(BaseModel):
    """Browser -> server: choose the thinking mode for the next answers of this session (the server may refuse it: quota)."""
    type: Literal["set_mode"] = "set_mode"
    mode: Literal["quick", "balanced", "deep"]


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=1500)


class SeedContext(BaseModel):
    """Browser -> server: the text conversation so far, so a call continues it (one shared context). Accepted once, before the first turn."""
    type: Literal["seed_context"] = "seed_context"
    history: list[HistoryTurn] = Field(max_length=12)


class ModeSet(BaseModel):
    """Server -> browser: the mode now in effect (the answer to set_mode, also when it was refused: `mode` is then the unchanged one)."""
    type: Literal["mode_set"] = "mode_set"
    mode: Literal["quick", "balanced", "deep"]
    accepted: bool = True


ControlMessage = Annotated[
    Union[Ping, Pong, State, Transcript, Vad, ClearAudio, AudioFormat, Error, AudioReceived, PlaybackStarted, PlaybackEnded,
          BargeInHint, Features, Interrupted, SetMode, SeedContext, ModeSet],
    Field(discriminator="type"),
]
_adapter: TypeAdapter = TypeAdapter(ControlMessage)


def parse_control(text: str) -> ControlMessage:
    """Parse a JSON text frame. Raises pydantic.ValidationError if invalid."""
    return _adapter.validate_json(text)
