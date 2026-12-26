"""The service does not answer: another speech-to-text entity hears the same utterance."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import contextlib
import time
from typing import ClassVar

from homeassistant.components import assist_pipeline, stt
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import Context, HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util
import pytest
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
)

from custom_components.speaker_id import client
from custom_components.speaker_id.const import (
    CONF_AGENT,
    CONF_FALLBACK_STT,
    CONF_PEOPLE,
    CONF_SERVICE_INFO,
    CONF_SET_USER,
    DOMAIN,
    EVENT_IDENTIFIED,
)
from custom_components.speaker_id.speaker import CURRENT

from .conftest import Stack, free_port, pcm, voice
from .test_integration import (
    AGENT,
    METADATA,
    SENSOR,
    STT,
    _options,
    _setup,
    _stream,
    _target,
    _transcribe,
)

OTHER = "stt.other"
AUDIO = pcm(voice(300, seed=5))
HEARD = "turn on the light"


class OtherStt(stt.SpeechToTextEntity):
    entity_id = OTHER
    supported_languages: ClassVar = ["de-DE", "pl-PL"]
    supported_formats: ClassVar = [stt.AudioFormats.WAV]
    supported_codecs: ClassVar = [stt.AudioCodecs.PCM]
    supported_bit_rates: ClassVar = [stt.AudioBitRates.BITRATE_16]
    supported_sample_rates: ClassVar = [stt.AudioSampleRates.SAMPLERATE_16000]
    supported_channels: ClassVar = [stt.AudioChannels.CHANNEL_MONO]

    def __init__(self) -> None:
        self.got: list[tuple[str, bytes]] = []

    async def async_process_audio_stream(self, metadata, stream) -> stt.SpeechResult:
        audio = b"".join([chunk async for chunk in stream])
        self.got.append((metadata.language, audio))
        return stt.SpeechResult(HEARD, stt.SpeechResultState.SUCCESS)


@pytest.fixture
async def other(hass: HomeAssistant) -> OtherStt:
    assert await async_setup_component(hass, "stt", {})
    entity = OtherStt()
    await hass.data[stt.DATA_COMPONENT].async_add_entities([entity])
    return entity


@contextlib.asynccontextmanager
async def _server(handler) -> AsyncIterator[int]:
    tasks = []

    async def handle(reader, writer) -> None:
        tasks.append(asyncio.current_task())
        with contextlib.suppress(asyncio.CancelledError, ConnectionError):
            writer.write(await handler(reader) or b"")
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        yield server.sockets[0].getsockname()[1]
    finally:
        server.close()
        for task in tasks:
            task.cancel()


def _use(entry: MockConfigEntry, port: int) -> None:
    entry.runtime_data.client.port = port


async def _check_fallback(hass: HomeAssistant, other: OtherStt, audio: bytes = AUDIO) -> None:
    async def run() -> None:
        result = await _transcribe(hass, audio)
        assert result == stt.SpeechResult(HEARD, stt.SpeechResultState.SUCCESS)
        speaker = CURRENT.get()  # spoken, but by an unknown voice
        assert speaker.speaker is speaker.person is speaker.user_id is speaker.probable is None
        assert speaker.reason == "service unavailable"
        who = await hass.services.async_call(
            DOMAIN, "get_speaker", blocking=True, return_response=True
        )
        assert who["person"] is None and who["reason"] == "service unavailable"

    other.got.clear()
    await hass.async_create_task(run())
    assert other.got == [("pl-PL", audio)]  # all of it, once, in the other's language


async def test_not_used_when_the_service_answers(hass, stack: Stack, entry, other) -> None:
    await _setup(hass, entry, **{CONF_FALLBACK_STT: OTHER})
    assert (await _transcribe(hass, AUDIO)).text == "jakie mam dzisiaj zajęcia"
    assert other.got == []


async def test_connection_refused(hass, stack: Stack, entry, other) -> None:
    stack.enroll("kasia", "Kasia", 300)
    await _setup(hass, entry, **{CONF_FALLBACK_STT: OTHER, CONF_PEOPLE: {"kasia": "person.kasia"}})
    events = []
    hass.bus.async_listen(EVENT_IDENTIFIED, events.append)
    await _transcribe(hass, AUDIO)
    await hass.async_block_till_done()
    assert hass.states.get(SENSOR).attributes["person"] == "person.kasia"
    events.clear()
    _use(entry, free_port())
    await _check_fallback(hass, other)
    await hass.async_block_till_done()
    assert [(e.data["person"], e.data["reason"]) for e in events] == [(None, "service unavailable")]
    sensor = hass.states.get(SENSOR)
    assert (sensor.state, sensor.attributes["person"]) == ("unknown", None)
    _use(entry, stack.port)  # back again, with the speaker
    assert (await _transcribe(hass, AUDIO)).text == "jakie mam dzisiaj zajęcia"
    assert CURRENT.get().person == "person.kasia"


@pytest.mark.parametrize("bytes_read", [0, 1, 3000])
async def test_dies_during_the_utterance(hass, stack, entry, other, bytes_read: int) -> None:
    await _setup(hass, entry, **{CONF_FALLBACK_STT: OTHER})

    async def some(reader) -> None:
        await reader.read(bytes_read)

    async with _server(some) as port:
        _use(entry, port)
        await _check_fallback(hass, other)


async def test_dies_during_the_answer(hass, stack, entry, other) -> None:
    await _setup(hass, entry, **{CONF_FALLBACK_STT: OTHER})

    async def half(reader) -> bytes:
        received = b""
        while b"audio-stop" not in received:
            received = received[-20:] + await reader.read(4096)
        return b'{"type": "transcript", "version": "1.5.4", "data_length": 500}\n{"te'

    async with _server(half) as port:
        _use(entry, port)
        await _check_fallback(hass, other)
        with pytest.raises(client.SpeakerIdError):  # setup: try again later
            async with _server(cut_info) as info_port:
                entry.runtime_data.client.port = info_port
                await entry.runtime_data.client.describe()


async def cut_info(reader) -> bytes:
    await reader.read(10)
    return b'{"type": "info", "version": "1.5.4", "data_length": 500}\n{"as'


async def test_options_saved_while_the_service_is_away(hass, stack, entry, other) -> None:
    """The form then has no voices; they must not lose their persons."""
    stack.enroll("kasia", "Kasia", 300)
    people = {"kasia": "person.kasia", "jan": "person.jan"}
    await _setup(hass, entry, **{CONF_PEOPLE: people})
    api_port = entry.runtime_data.client.api_port
    entry.runtime_data.client.api_port = free_port()
    form = await _options(hass, entry, "people")
    await hass.config_entries.options.async_configure(form["flow_id"], {CONF_FALLBACK_STT: OTHER})
    await hass.async_block_till_done()
    assert entry.options[CONF_PEOPLE] == people
    # and with it, a voice in the form can still be cleared
    entry.runtime_data.client.api_port = api_port
    form = await _options(hass, entry, "people")
    await hass.config_entries.options.async_configure(form["flow_id"], {CONF_FALLBACK_STT: OTHER})
    await hass.async_block_till_done()
    assert entry.options[CONF_PEOPLE] == {"jan": "person.jan"}


async def _open_form(hass, entry, stack: Stack, up: bool) -> str:
    entry.runtime_data.client.api_port = stack.api_port if up else free_port()
    return (await _options(hass, entry, "people"))["flow_id"]


@pytest.mark.parametrize("save_up", [True, False])
async def test_service_comes_or_goes_while_the_form_is_open(
    hass, stack, entry, other, save_up: bool
) -> None:
    """Only the voices shown in the form are changed, by what was entered."""
    stack.enroll("kasia", "Kasia", 300)
    people = {"kasia": "person.kasia", "jan": "person.jan"}
    await _setup(hass, entry, **{CONF_PEOPLE: people})

    async def save(open_up: bool, values: dict) -> None:
        flow_id = await _open_form(hass, entry, stack, open_up)
        entry.runtime_data.client.api_port = stack.api_port if save_up else free_port()
        await hass.config_entries.options.async_configure(flow_id, values)
        await hass.async_block_till_done()

    await save(False, {CONF_FALLBACK_STT: OTHER})
    assert entry.options[CONF_PEOPLE] == people
    await save(True, {"Kasia (kasia)": "person.new"})
    assert entry.options[CONF_PEOPLE] == {"kasia": "person.new", "jan": "person.jan"}
    assert "Kasia (kasia)" not in entry.options
    await save(True, {})
    assert entry.options[CONF_PEOPLE] == {"jan": "person.jan"}


@pytest.mark.parametrize("case", ["usable", "none", "missing", "enrolling"])
async def test_slow_answer(hass, stack, entry, other, monkeypatch, case: str) -> None:
    """The time limit is only for when there is something to use instead."""
    monkeypatch.setattr("custom_components.speaker_id.stt.ANSWER_TIMEOUT", 0.2)
    options = {} if case == "none" else {CONF_FALLBACK_STT: OTHER}
    await _setup(hass, entry, **options)
    if case == "missing":
        await other.async_remove()
    if case == "enrolling":
        start = {"speaker": "kasia", "count": 2}
        await hass.services.async_call(DOMAIN, "start_enrollment", start, blocking=True)

    async def slow(reader) -> bytes:
        received = b""
        while b"audio-stop" not in received:
            received = received[-20:] + await reader.read(4096)
        await asyncio.sleep(0.6)
        return b'{"type": "transcript", "data": {"text": "slow"}}\n'

    async with _server(slow) as port:
        _use(entry, port)
        assert (await _transcribe(hass, AUDIO)).text == (HEARD if case == "usable" else "slow")


async def test_last_utterance_is_not_an_earlier_one(hass, stack, entry, other) -> None:
    """The service still has the previous speaker's recording: not to announce or to learn."""
    stack.enroll("kasia", "Kasia", 300)
    await _setup(hass, entry, **{CONF_FALLBACK_STT: OTHER})
    await _transcribe(hass, AUDIO)
    assert (await entry.runtime_data.client.last_audio())[0]
    _use(entry, free_port())
    await _transcribe(hass, AUDIO)
    for action, data in (("announce_last", {}), ("add_last_sample", {"speaker": "kasia"})):
        with pytest.raises(HomeAssistantError, match="did not hear the last utterance"):
            await hass.services.async_call(DOMAIN, action, data, blocking=True)
    _use(entry, stack.port)
    await _transcribe(hass, AUDIO)
    assert (await entry.runtime_data.client.last_audio())[0]


async def test_samples_are_not_commands(hass, stack, entry, other) -> None:
    await _setup(hass, entry, **{CONF_FALLBACK_STT: OTHER})

    async def away() -> stt.SpeechResultState:
        _use(entry, free_port())
        result = await _transcribe(hass, AUDIO)
        _use(entry, stack.port)
        return result.result

    start = {"speaker": "kasia", "count": 2}
    error, success = stt.SpeechResultState.ERROR, stt.SpeechResultState.SUCCESS
    await hass.services.async_call(DOMAIN, "start_enrollment", start, blocking=True)
    assert await away() is error
    await _transcribe(hass, AUDIO)
    assert await away() is error
    await _transcribe(hass, AUDIO)  # the last sample
    assert await away() is success
    await hass.services.async_call(DOMAIN, "start_enrollment", start, blocking=True)
    await hass.services.async_call(DOMAIN, "stop_enrollment", blocking=True)
    assert await away() is success
    # a series that was given up does not switch the fallback off for good
    await hass.services.async_call(DOMAIN, "start_enrollment", start, blocking=True)
    entry.runtime_data.enrolling_until -= 121
    assert await away() is success


async def test_coming_back_does_not_cut_off_a_series(
    hass, stack, entry, other, monkeypatch
) -> None:
    await _setup(hass, entry, **{CONF_FALLBACK_STT: OTHER})
    from custom_components import speaker_id

    async def refuse(_client):
        raise client.SpeakerIdError("away")

    with monkeypatch.context() as patch:
        patch.setattr(speaker_id, "_service_info", refuse)
        assert await hass.config_entries.async_reload(entry.entry_id)
    runtime = entry.runtime_data
    start = {"speaker": "kasia", "count": 1}
    await hass.services.async_call(DOMAIN, "start_enrollment", start, blocking=True)
    async_fire_time_changed(hass, dt_util.utcnow() + client_retry())
    await asyncio.sleep(0.1)
    await hass.async_block_till_done()
    assert entry.runtime_data is runtime
    await _transcribe(hass, AUDIO)  # the only sample: done
    async_fire_time_changed(hass, dt_util.utcnow() + 3 * client_retry())
    await asyncio.sleep(0.2)
    await hass.async_block_till_done()
    assert entry.runtime_data is not runtime


async def test_check_does_not_load_an_unloaded_entry(
    hass, stack, entry, other, monkeypatch
) -> None:
    await _setup(hass, entry, **{CONF_FALLBACK_STT: OTHER})
    answer = asyncio.Event()

    async def late(_client):
        await answer.wait()
        return entry.data[CONF_SERVICE_INFO]

    async def refuse(_client):
        raise client.SpeakerIdError("away")

    monkeypatch.setattr("custom_components.speaker_id._service_info", refuse)
    assert await hass.config_entries.async_reload(entry.entry_id)
    monkeypatch.setattr("custom_components.speaker_id._service_info", late)
    async_fire_time_changed(hass, dt_util.utcnow() + client_retry())
    await asyncio.sleep(0.05)
    assert await hass.config_entries.async_unload(entry.entry_id)
    answer.set()
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.NOT_LOADED


@pytest.mark.parametrize("reads", [True, False])
async def test_hangs(hass, stack, entry, other, monkeypatch, reads: bool) -> None:
    """Accepts the connection and never answers (reads: takes the audio)."""
    monkeypatch.setattr("custom_components.speaker_id.stt.ANSWER_TIMEOUT", 0.3)
    monkeypatch.setattr(client, "WRITE_TIMEOUT", 0.3)
    await _setup(hass, entry, **{CONF_FALLBACK_STT: OTHER})

    async def hang(reader) -> None:
        while reads and await reader.read(4096):
            pass
        await asyncio.sleep(30)

    async with _server(hang) as port:
        _use(entry, port)
        started = time.monotonic()
        # not read: more than the network buffers take, so sending and closing get stuck
        await _check_fallback(hass, other, AUDIO if reads else AUDIO * 200)
        assert time.monotonic() - started < 2


async def test_host_is_off(hass, stack, entry, other, monkeypatch) -> None:
    """No answer to the connection at all."""
    monkeypatch.setattr(client, "CONNECT_TIMEOUT", 0.2)
    await _setup(hass, entry, **{CONF_FALLBACK_STT: OTHER})

    async def never(*_args, **_kwargs):
        await asyncio.sleep(30)

    monkeypatch.setattr("wyoming.client.asyncio.open_connection", never)
    await _check_fallback(hass, other)


@pytest.mark.parametrize("fallback", [None, STT, "stt.missing"])
async def test_no_usable_fallback(hass, stack, entry, other, fallback: str | None) -> None:
    await _setup(hass, entry, **({CONF_FALLBACK_STT: fallback} if fallback else {}))
    _use(entry, free_port())
    assert (await _transcribe(hass, AUDIO)).result is stt.SpeechResultState.ERROR
    assert other.got == []


async def test_language_the_other_does_not_know(hass, stack, entry, other) -> None:
    await _setup(hass, entry, **{CONF_FALLBACK_STT: OTHER})
    _use(entry, free_port())
    other.supported_languages = ["de-DE"]
    assert (await _transcribe(hass, AUDIO)).result is stt.SpeechResultState.ERROR
    assert other.got == []


async def test_pipeline(hass, stack, entry, other) -> None:
    """The whole way: the agent gets the text, not as the user who spoke before."""
    from homeassistant.components.assist_pipeline.pipeline import KEY_ASSIST_PIPELINE

    stack.enroll("kasia", "Kasia", 300)
    hass.states.async_set("person.kasia", "home", {"user_id": "user-kasia"})
    agent_id, target = _target(hass)
    options = {CONF_AGENT: agent_id, CONF_SET_USER: True, CONF_PEOPLE: {"kasia": "person.kasia"}}
    await _setup(hass, entry, **options, **{CONF_FALLBACK_STT: OTHER})
    assert await async_setup_component(hass, "assist_pipeline", {})
    none = dict.fromkeys(
        ("tts_engine", "tts_language", "tts_voice", "wake_word_entity", "wake_word_id")
    )
    pipeline = await hass.data[KEY_ASSIST_PIPELINE].pipeline_store.async_create_item(
        {
            "conversation_engine": AGENT,
            "conversation_language": "pl",
            "language": "pl",
            "name": "Test",
            "stt_engine": STT,
            "stt_language": "pl",
            **none,
        }
    )
    for port in (stack.port, free_port()):
        _use(entry, port)
        await assist_pipeline.async_pipeline_from_audio_stream(
            hass,
            context=Context(),
            event_callback=lambda _event: None,
            stt_metadata=METADATA,
            stt_stream=_stream(AUDIO),
            pipeline_id=pipeline.id,
            end_stage=assist_pipeline.PipelineStage.INTENT,
            conversation_id="one",
        )
    before, after = target.inputs[-2:]
    assert before.context.user_id == "user-kasia"
    assert after.text == HEARD
    assert after.context.user_id is None
    assert "Kasia" not in (after.extra_system_prompt or "")


async def test_start_without_the_service(hass, stack, entry, other) -> None:
    await _setup(hass, entry, **{CONF_FALLBACK_STT: OTHER})
    assert entry.data[CONF_SERVICE_INFO]["languages"] == ["pl"]
    data = dict(entry.data)
    hass.config_entries.async_update_entry(entry, data={**data, "port": free_port()})
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED  # reloaded, or still the one before
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED
    await _check_fallback(hass, other)

    # still away: nothing changes
    runtime = entry.runtime_data
    async_fire_time_changed(hass, dt_util.utcnow() + client_retry())
    await hass.async_block_till_done()
    assert entry.runtime_data is runtime
    # back: set up again with everything
    entry.runtime_data.client.port = stack.port
    object.__setattr__(entry, "data", type(entry.data)(data))
    async_fire_time_changed(hass, dt_util.utcnow() + 2 * client_retry())
    await asyncio.sleep(0.2)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data is not runtime
    assert (await _transcribe(hass, AUDIO)).text == "jakie mam dzisiaj zajęcia"
    # and no longer checked
    runtime = entry.runtime_data
    async_fire_time_changed(hass, dt_util.utcnow() + 4 * client_retry())
    await asyncio.sleep(0.1)
    await hass.async_block_till_done()
    assert entry.runtime_data is runtime


def client_retry():
    from custom_components.speaker_id import RETRY_INTERVAL

    return RETRY_INTERVAL * 1.1


@pytest.mark.parametrize("fallback", [True, False])
async def test_start_without_the_service_not_possible(hass, stack, entry, fallback: bool) -> None:
    """Never seen the service, or nothing to use instead: try again later, as before."""
    info = {} if fallback else {CONF_SERVICE_INFO: {"name": "x", "languages": ["pl"]}}
    entry.add_to_hass(hass)
    hass.config_entries.async_update_entry(
        entry,
        data={**entry.data, **info, "port": free_port()},
        options={CONF_FALLBACK_STT: OTHER} if fallback else {},
    )
    assert not await hass.config_entries.async_setup(entry.entry_id)
    assert entry.state is ConfigEntryState.SETUP_RETRY


async def test_option_is_saved(hass, stack, entry, other) -> None:
    await _setup(hass, entry)
    form = await _options(hass, entry, "people")
    result = await hass.config_entries.options.async_configure(
        form["flow_id"], {CONF_FALLBACK_STT: OTHER}
    )
    await hass.async_block_till_done()
    assert result["type"] == "create_entry"
    assert entry.options[CONF_FALLBACK_STT] == OTHER
