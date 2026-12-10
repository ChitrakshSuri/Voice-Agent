"""One assistant response ("generation"). Every audio frame, `clear_audio` and playback acknowledgement carries the
generation id, so a late frame from a cancelled response can never be mistaken for the current one."""
from dataclasses import dataclass


@dataclass
class ResponseContext:
    generation_id: int
    turn_id: str
    cancelled: bool = False
    played_until_ms: int = 0  # how much of this response the browser reports it actually played
