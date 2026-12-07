import pytest
from pydantic import ValidationError

from app.protocol import ClearAudio, Ping, State, Transcript, Vad, parse_control


def test_parse_each_type():
    assert isinstance(parse_control('{"type":"ping"}'), Ping)
    assert isinstance(parse_control('{"type":"clear_audio"}'), ClearAudio)
    assert parse_control('{"type":"state","state":"speaking"}') == State(state="speaking")
    assert parse_control('{"type":"vad","speaking":true}') == Vad(speaking=True)
    t = parse_control('{"type":"transcript","text":"hi","final":true}')
    assert isinstance(t, Transcript) and t.final is True and t.role == "user"
    assert Transcript(text="hi", final=False).model_dump_json() == '{"type":"transcript","text":"hi","final":false,"role":"user"}'


@pytest.mark.parametrize("bad", ['{"type":"nope"}', "garbage", '{"type":"state","state":"dancing"}'])
def test_invalid_rejected(bad):
    with pytest.raises(ValidationError):
        parse_control(bad)
