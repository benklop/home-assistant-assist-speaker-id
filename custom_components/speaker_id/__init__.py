"""Assist Speaker ID: who is talking to Assist (wyoming-speaker-id)."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import logging
import time
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_HOST, CONF_PORT, Platform
from homeassistant.core import (
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    SupportsResponse,
    callback,
)
from homeassistant.exceptions import ConfigEntryNotReady, HomeAssistantError
from homeassistant.helpers import config_validation as cv, entity_registry as er
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.helpers.typing import ConfigType
import voluptuous as vol

from .announcement import async_announce, async_setup_announcements
from .client import SpeakerIdClient, SpeakerIdError
from .const import (
    CONF_API_PORT,
    CONF_API_TOKEN,
    CONF_FALLBACK_STT,
    CONF_PEOPLE,
    CONF_PROBABLE_THRESHOLD,
    CONF_SERVICE_INFO,
    DEFAULT_PROBABLE_THRESHOLD,
    DEFAULT_SAMPLES,
    DOMAIN,
    ENTITY_IDS,
    EVENT_IDENTIFIED,
    LEGACY_OBJECT_IDS,
    SIGNAL_RESULT,
)
from .enrollment import ENROLLMENT_PAUSE, async_start_enrollment, async_stop_enrollment
from .guide import Guide
from .speaker import CURRENT, SpeakerResult

_LOGGER = logging.getLogger(__name__)

PLATFORMS = [
    Platform.BUTTON,
    Platform.CONVERSATION,
    Platform.NUMBER,
    Platform.SELECT,
    Platform.SENSOR,
    Platform.STT,
]
CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)

# started without the service: how often to look whether it is back
RETRY_INTERVAL = timedelta(minutes=1)

SPEAKER = vol.All(cv.string, vol.Match(r"^[a-z0-9_]{1,32}$"))


@dataclass
class RuntimeData:
    client: SpeakerIdClient
    asr_name: str
    languages: list[str]
    last: SpeakerResult | None = None
    guide: Guide | None = None  # guided enrollment (the satellite asks by itself)
    enrolling_until: float = 0.0  # utterances are samples (time.monotonic), see enrollment.py
    enrolled: int = 0  # samples of the current enrollment (did this utterance add one)
    # the device's choices for recording a voiceprint (select and number entities)
    person: str | None = None
    satellite: str | None = None
    samples: int = DEFAULT_SAMPLES
    # the last calibration from the device: {"report": …, "names": {speaker: name}}
    calibration: dict[str, Any] | None = None
    # an options change that needs no reload (a person mapped to a voice by the device)
    skip_reload: bool = False


type SpeakerIdConfigEntry = ConfigEntry[RuntimeData]


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    _register_services(hass)
    async_setup_announcements(hass)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: SpeakerIdConfigEntry) -> bool:
    client = SpeakerIdClient(
        async_get_clientsession(hass),
        entry.data[CONF_HOST],
        entry.data[CONF_PORT],
        entry.data[CONF_API_PORT],
        entry.data.get(CONF_API_TOKEN),
    )
    try:
        service = await _service_info(client)
    except SpeakerIdError as err:
        # with another STT to use meanwhile, voice must work without the service as well
        known = entry.data.get(CONF_SERVICE_INFO)
        if not known or not entry.options.get(CONF_FALLBACK_STT):
            raise ConfigEntryNotReady(str(err)) from err
        _LOGGER.warning("Starting without the service: %s", err)
        service = known
        _reload_when_back(hass, entry, client)
    if entry.data.get(CONF_SERVICE_INFO) != service:
        hass.config_entries.async_update_entry(
            entry, data={**entry.data, CONF_SERVICE_INFO: service}
        )
    entry.runtime_data = RuntimeData(client, service["name"], service["languages"])
    _migrate_entity_ids(hass, entry)
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_options_updated))
    return True


async def _service_info(client: SpeakerIdClient) -> dict[str, Any]:
    info = await client.describe()
    if not info.asr:
        raise SpeakerIdError("the service reports no speech-to-text program")
    asr = info.asr[0]
    languages = sorted({lang for m in asr.models if m.installed for lang in m.languages})
    return {"name": asr.name, "languages": languages}


@callback
def _reload_when_back(
    hass: HomeAssistant, entry: SpeakerIdConfigEntry, client: SpeakerIdClient
) -> None:
    async def check(_now: datetime) -> None:
        if time.monotonic() < entry.runtime_data.enrolling_until:
            return  # a reload would cut the series off: next time
        with contextlib.suppress(SpeakerIdError):
            await _service_info(client)
            if not unloaded:
                hass.config_entries.async_schedule_reload(entry.entry_id)

    unloaded: list[bool] = []
    entry.async_on_unload(async_track_time_interval(hass, check, RETRY_INTERVAL))
    entry.async_on_unload(lambda: unloaded.append(True))


async def async_unload_entry(hass: HomeAssistant, entry: SpeakerIdConfigEntry) -> bool:
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)


async def _options_updated(hass: HomeAssistant, entry: SpeakerIdConfigEntry) -> None:
    if entry.runtime_data.skip_reload:  # the person mapping is read live: keep the enrollment
        entry.runtime_data.skip_reload = False
        return
    await hass.config_entries.async_reload(entry.entry_id)


@callback
def async_handle_result(
    hass: HomeAssistant, entry: SpeakerIdConfigEntry, result: SpeakerResult
) -> SpeakerResult:
    """Add the mapped person and user, remember, announce (event, sensor)."""
    person, user_id = person_of(hass, entry, result.speaker)
    probable = _probable_speaker(entry, result)
    if probable:
        probable_person, probable_user_id = person_of(hass, entry, probable)
        state = hass.states.get(probable_person) if probable_person else None
        result = replace(
            result,
            probable=probable,
            probable_name=state.name if state else probable.title(),
            probable_person=probable_person,
            probable_user_id=probable_user_id,
        )
    added = None
    if result.enrollment is not None:
        done = int(result.enrollment.get("done", 0))
        added = done > entry.runtime_data.enrolled
        entry.runtime_data.enrolled = done
    series = result.enrollment or {}
    more = int(series.get("done", 0)) < int(series.get("count", 0))
    entry.runtime_data.enrolling_until = time.monotonic() + ENROLLMENT_PAUSE if more else 0.0
    result = replace(result, person=person, user_id=user_id, sample_added=added)
    entry.runtime_data.last = result
    if entry.runtime_data.guide is not None:
        entry.runtime_data.guide.on_result(result)
    hass.bus.async_fire(EVENT_IDENTIFIED, {"entry_id": entry.entry_id, **result.as_dict()})
    async_dispatcher_send(hass, SIGNAL_RESULT.format(entry_id=entry.entry_id), result)
    return result


def person_of(
    hass: HomeAssistant, entry: SpeakerIdConfigEntry, speaker: str | None
) -> tuple[str | None, str | None]:
    """The person entity mapped to a voice in the options, and that person's HA user."""
    person = entry.options.get(CONF_PEOPLE, {}).get(speaker or "")
    user_id = None
    if person and (state := hass.states.get(person)):
        user_id = state.attributes.get("user_id")
    return person, user_id


def _probable_speaker(entry: SpeakerIdConfigEntry, result: SpeakerResult) -> str | None:
    """Unrecognized voice: the most similar speaker, when at least ``probable_threshold``.

    Below their own threshold or too close to the runner-up - not certain enough to act as
    that person (no ``user_id``), but enough to say „I think it is Anna”. Too short an
    utterance or an enrollment sample says nothing.
    """
    if result.speaker or not result.scores or result.enrollment is not None:
        return None
    if result.reason.startswith("too short"):
        return None
    best, score = max(result.scores.items(), key=lambda item: item[1])
    floor = entry.options.get(CONF_PROBABLE_THRESHOLD, DEFAULT_PROBABLE_THRESHOLD)
    return best if score >= floor else None


def _migrate_entity_ids(hass: HomeAssistant, entry: SpeakerIdConfigEntry) -> None:
    """Rename entities of earlier versions (ids built by HA from the translated name, e.g.
    sensor.speaker_id_ostatni_mowca) to the language-independent ones (``ENTITY_IDS``).

    Only the default ids are renamed; ids changed by the user are left alone.
    """
    registry = er.async_get(hass)
    for key, new_entity_id in ENTITY_IDS.items():
        domain = new_entity_id.split(".")[0]
        entity_id = registry.async_get_entity_id(domain, DOMAIN, f"{entry.entry_id}-{key}")
        if entity_id is None or entity_id.split(".")[1] not in LEGACY_OBJECT_IDS.get(key, ()):
            continue
        if registry.async_get(new_entity_id) is None:
            registry.async_update_entity(entity_id, new_entity_id=new_entity_id)


def device_info(entry: SpeakerIdConfigEntry) -> DeviceInfo:
    """One service device for the STT, agent and sensor entities."""
    return DeviceInfo(
        identifiers={(DOMAIN, entry.entry_id)},
        name="Assist Speaker ID",
        manufacturer="wyoming-speaker-id",
        model=entry.runtime_data.asr_name,
        entry_type=DeviceEntryType.SERVICE,
    )


def _entry(hass: HomeAssistant) -> SpeakerIdConfigEntry:
    entries = hass.config_entries.async_loaded_entries(DOMAIN)
    if not entries:
        raise HomeAssistantError("Assist Speaker ID is not set up")
    return entries[0]


def _client(hass: HomeAssistant) -> SpeakerIdClient:
    return _entry(hass).runtime_data.client


def _register_services(hass: HomeAssistant) -> None:
    async def call(path: str, method: str, json: Any = None) -> Any:
        try:
            return await _client(hass).api(method, path, json)
        except SpeakerIdError as err:
            raise HomeAssistantError(str(err)) from err

    async def start_enrollment(service: ServiceCall) -> ServiceResponse:
        return await async_start_enrollment(
            hass,
            _entry(hass),
            service.data["speaker"],
            service.data.get("name"),
            service.data["count"],
            service.data.get("satellite"),
        )

    async def stop_enrollment(service: ServiceCall) -> ServiceResponse:
        return await async_stop_enrollment(hass, _entry(hass))

    async def add_last_sample(service: ServiceCall) -> ServiceResponse:
        try:
            _client(hass).check_last()
        except LookupError as err:
            raise HomeAssistantError(str(err)) from err
        return await call(f"speakers/{service.data['speaker']}/samples/last", "POST")

    async def delete_speaker(service: ServiceCall) -> ServiceResponse:
        return await call(f"speakers/{service.data['speaker']}", "DELETE")

    async def reset_speaker(service: ServiceCall) -> ServiceResponse:
        """All samples and recordings of the speaker deleted - enrollment starts over."""
        return await call(f"speakers/{service.data['speaker']}/reset", "POST")

    async def rebuild_voiceprints(service: ServiceCall) -> ServiceResponse:
        return await call("rebuild", "POST")

    async def set_speaker(service: ServiceCall) -> ServiceResponse:
        body = {"name": service.data.get("name"), "threshold": service.data.get("threshold")}
        return await call(f"speakers/{service.data['speaker']}", "PUT", body)

    async def list_speakers(service: ServiceCall) -> ServiceResponse:
        return {"speakers": await call("speakers", "GET")}

    async def get_speaker(service: ServiceCall) -> ServiceResponse:
        """Who gave the command that is being handled (nobody when it was not spoken).

        An automation started by a sentence trigger runs in the pipeline's own context, so
        this is always its own speaker, also when somebody else talks to another satellite.
        """
        result = CURRENT.get() or SpeakerResult(None, None, 0.0, reason="not spoken")
        answer = result.as_dict()
        del answer["enrollment"]
        return {
            **answer,
            "carried_over": result.carried_over,
            "age": round(time.monotonic() - result.at, 1),
        }

    async def announce_last(service: ServiceCall) -> ServiceResponse:
        """The last utterance (the speaker's own recording) on other speakers."""
        try:
            done = await async_announce(
                hass,
                _client(hass),
                exclude=service.data.get("exclude"),
                satellites=service.data.get("satellites"),
                media_players=service.data.get("media_players"),
                preannounce=service.data["preannounce"],
                max_age=service.data["max_age"],
                prefer_players=service.data["prefer_players"],
            )
        except LookupError as err:
            raise HomeAssistantError(f"No recording to announce: {err}") from err
        except SpeakerIdError as err:
            raise HomeAssistantError(str(err)) from err
        return {"satellites": done.satellites, "media_players": done.media_players}

    async def calibrate(service: ServiceCall) -> ServiceResponse:
        suffix = "?apply=1" if service.data.get("apply") else ""
        return await call(f"calibrate{suffix}", "POST")

    only_speaker = vol.Schema({vol.Required("speaker"): SPEAKER})
    services = {
        "start_enrollment": (
            start_enrollment,
            vol.Schema(
                {
                    vol.Required("speaker"): SPEAKER,
                    vol.Optional("name"): cv.string,
                    vol.Optional("count", default=10): vol.All(int, vol.Range(1, 50)),
                    vol.Optional("satellite"): cv.entity_domain("assist_satellite"),
                }
            ),
        ),
        "stop_enrollment": (stop_enrollment, vol.Schema({})),
        "add_last_sample": (add_last_sample, only_speaker),
        "delete_speaker": (delete_speaker, only_speaker),
        "reset_speaker": (reset_speaker, only_speaker),
        "rebuild_voiceprints": (rebuild_voiceprints, vol.Schema({})),
        "set_speaker": (
            set_speaker,
            vol.Schema(
                {
                    vol.Required("speaker"): SPEAKER,
                    vol.Optional("name"): cv.string,
                    vol.Optional("threshold"): vol.Any(None, vol.Coerce(float)),
                }
            ),
        ),
        "list_speakers": (list_speakers, vol.Schema({})),
        "get_speaker": (get_speaker, vol.Schema({})),
        "announce_last": (
            announce_last,
            vol.Schema(
                {
                    vol.Optional("satellites"): cv.entity_ids,
                    vol.Optional("media_players"): cv.entity_ids,
                    vol.Optional("exclude"): cv.entity_id,
                    vol.Optional("preannounce", default=True): bool,
                    vol.Optional("prefer_players", default=False): bool,
                    vol.Optional("max_age", default=60): vol.All(
                        vol.Coerce(float), vol.Range(1, 600)
                    ),
                }
            ),
        ),
        "calibrate": (calibrate, vol.Schema({vol.Optional("apply", default=False): bool})),
    }
    for name, (handler, schema) in services.items():
        response = SupportsResponse.ONLY if name == "get_speaker" else SupportsResponse.OPTIONAL
        hass.services.async_register(
            DOMAIN, name, handler, schema=schema, supports_response=response
        )
