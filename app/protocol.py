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
    """Server tells the browser to drop queued playback audio (barge-in)."""
    type: Literal["clear_audio"] = "clear_audio"


class AudioFormat(BaseModel):
    """Server tells the browser what the binary audio frames it will receive are (set the player)."""
    type: Literal["audio_format"] = "audio_format"
    sample_rate: int
    encoding: Literal["pcm_s16le"] = "pcm_s16le"
    channels: int = 1


class PlaybackStarted(BaseModel):
    """Browser -> server: the player's queue just became non-empty (audio is audible)."""
    type: Literal["playback_started"] = "playback_started"


class PlaybackEnded(BaseModel):
    """Browser -> server: the player's queue just drained (everything received was played)."""
    type: Literal["playback_ended"] = "playback_ended"


ControlMessage = Annotated[
    Union[Ping, Pong, State, Transcript, Vad, ClearAudio, AudioFormat, Error, PlaybackStarted, PlaybackEnded],
    Field(discriminator="type"),
]
_adapter: TypeAdapter = TypeAdapter(ControlMessage)


def parse_control(text: str) -> ControlMessage:
    """Parse a JSON text frame. Raises pydantic.ValidationError if invalid."""
    return _adapter.validate_json(text)
