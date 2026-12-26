"""Speech to text through wyoming-speaker-id: the transcript plus who spoke."""

from __future__ import annotations

from collections.abc import AsyncIterable
from dataclasses import replace
import logging

from homeassistant.components import stt
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util import language as language_util

from . import SpeakerIdConfigEntry, async_handle_result, device_info
from .client import SpeakerIdError
from .const import CONF_FALLBACK_STT, ENTITY_IDS
from .conversations import identify
from .speaker import CURRENT, SpeakerResult

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: SpeakerIdConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    async_add_entities([SpeakerIdStt(entry)])


class SpeakerIdStt(stt.SpeechToTextEntity):
    _attr_has_entity_name = True
    _attr_translation_key = "stt"

    def __init__(self, entry: SpeakerIdConfigEntry) -> None:
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}-stt"
        self.entity_id = ENTITY_IDS["stt"]  # the same in every HA language
        self._attr_device_info = device_info(entry)
        self._attr_extra_state_attributes = {"asr": entry.runtime_data.asr_name}

    @property
    def supported_languages(self) -> list[str]:
        return self._entry.runtime_data.languages

    @property
    def supported_formats(self) -> list[stt.AudioFormats]:
        return [stt.AudioFormats.WAV]

    @property
    def supported_codecs(self) -> list[stt.AudioCodecs]:
        return [stt.AudioCodecs.PCM]

    @property
    def supported_bit_rates(self) -> list[stt.AudioBitRates]:
        return [stt.AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[stt.AudioSampleRates]:
        return [stt.AudioSampleRates.SAMPLERATE_16000]

    @property
    def supported_channels(self) -> list[stt.AudioChannels]:
        return [stt.AudioChannels.CHANNEL_MONO]

    async def async_process_audio_stream(
        self, metadata: stt.SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> stt.SpeechResult:
        # nothing from an earlier utterance may leak into this run
        CURRENT.set(None)
        heard: list[bytes] = []

        async def keep() -> AsyncIterable[bytes]:
            async for audio in stream:
                heard.append(audio)
                yield audio

        problem = "no transcript"
        try:
            answer = await self._entry.runtime_data.client.transcribe(metadata.language, keep())
        except (OSError, EOFError, SpeakerIdError) as err:
            answer, problem = None, str(err) or type(err).__name__
        if answer is None:
            return await self._fallback(metadata, heard, stream, problem)
        text, data = answer
        result = SpeakerResult.from_transcript(data)
        if result is not None:
            # the conversation agent runs later in the same pipeline task and reads it
            result = async_handle_result(self.hass, self._entry, result)
            CURRENT.set(identify(self.hass, self._entry, result))
        return stt.SpeechResult(text, stt.SpeechResultState.SUCCESS)

    async def _fallback(
        self,
        metadata: stt.SpeechMetadata,
        heard: list[bytes],
        rest: AsyncIterable[bytes],
        problem: str,
    ) -> stt.SpeechResult:
        """The same utterance through the other STT entity: the text, without the speaker."""
        entity_id = self._entry.options.get(CONF_FALLBACK_STT)
        engine = None
        if entity_id and entity_id != self.entity_id:
            engine = stt.async_get_speech_to_text_entity(self.hass, entity_id)
        languages = engine and language_util.matches(
            metadata.language, engine.supported_languages, country=self.hass.config.country
        )
        if engine is not None and languages:
            metadata = replace(metadata, language=languages[0])
        if engine is None or not languages or not engine.check_metadata(metadata):
            _LOGGER.error("Speech to text failed: %s", problem)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        _LOGGER.warning("Speech to text failed (%s), using %s", problem, entity_id)
        # spoken by nobody in particular: not the same as a typed command (no speaker at all)
        # (the sensor must not go on naming the previous speaker either)
        unknown = SpeakerResult(None, None, 0.0, reason="service unavailable")
        CURRENT.set(async_handle_result(self.hass, self._entry, unknown))

        async def audio() -> AsyncIterable[bytes]:
            for chunk in heard:
                yield chunk
            async for chunk in rest:
                yield chunk

        return await engine.internal_async_process_audio_stream(metadata, audio())
