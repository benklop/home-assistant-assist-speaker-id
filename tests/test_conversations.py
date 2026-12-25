"""Several people (and unknown voices) in one conversation of a voice satellite, through the
real assist pipeline: speech to text, then the agent, with the conversation it keeps."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from unittest.mock import patch

from freezegun.api import FrozenDateTimeFactory
from homeassistant.components import assist_pipeline, conversation
from homeassistant.components.assist_pipeline.pipeline import KEY_ASSIST_PIPELINE
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import chat_session, intent
from homeassistant.setup import async_setup_component
import pytest
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_capture_events,
    async_fire_time_changed,
)

from custom_components.speaker_id import conversations as module
from custom_components.speaker_id.const import (
    CONF_AGENT,
    CONF_PEOPLE,
    CONF_SET_USER,
    DOMAIN,
    EVENT_IDENTIFIED,
)
from custom_components.speaker_id.speaker import CURRENT

from .conftest import FakeAsr, Stack, chat_owner, pcm, voice
from .test_integration import AGENT, METADATA, SENSOR, STT, _setup, _stream

JAN, KASIA = 180, 300  # pitches
SHORT = {"seconds": 0.4}  # too short to say who it is
QUESTION = "Shall I close the garage?"


class ChatAgent(conversation.AbstractConversationAgent):
    """Target agent that keeps its history in the chat log, like an LLM agent does."""

    def __init__(self, hass: HomeAssistant) -> None:
        self.hass = hass
        self.inputs: list[conversation.ConversationInput] = []
        self.history: list[list[str]] = []  # what the agent saw before each request
        self.speakers: list = []
        self.fail: BaseException | None = None
        self.reply: str | None = None
        self.roles: list[list[str]] = []

    @property
    def supported_languages(self) -> list[str]:
        return ["pl"]

    async def async_process(
        self, user_input: conversation.ConversationInput
    ) -> conversation.ConversationResult:
        self.inputs.append(user_input)
        self.speakers.append(CURRENT.get())
        reply = f"answer {len(self.inputs)}" if self.reply is None else self.reply

        async def deltas():
            yield {"role": "assistant"}
            yield {"content": reply}

        # an entity agent gets its session with the request's context (so does this one)
        with (
            chat_session.async_get_chat_session(
                self.hass, user_input.conversation_id, **chat_owner(user_input.context)
            ) as session,
            conversation.async_get_chat_log(self.hass, session, user_input) as chat_log,
        ):
            self.roles.append([c.role for c in chat_log.content])
            if self.fail:
                raise self.fail
            self.history.append([c.content for c in chat_log.content[:-1] if c.role != "system"])
            async for _ in chat_log.async_add_delta_content_stream("test_agent", deltas()):
                pass
        response = intent.IntentResponse(language="pl")
        response.async_set_speech(reply)
        return conversation.ConversationResult(
            response=response, conversation_id=session.conversation_id
        )


class Satellite:
    """Runs the pipeline the way a voice satellite does, keeping its conversation."""

    def __init__(self, hass: HomeAssistant, pipeline_id: str) -> None:
        self.hass = hass
        self.pipeline_id = pipeline_id
        self.conversation_id: str | None = None
        self.deltas: list[str] = []
        self.user_id: str | None = None  # somebody logged in: the Assist dialog, an app

    def _session(self):
        # like assist_satellite: the conversation is opened without an owner
        return chat_session.async_get_chat_session(
            self.hass, self.conversation_id, **chat_owner(None)
        )

    async def says(self, pitch: float, end=assist_pipeline.PipelineStage.INTENT, **kwargs) -> str:
        """Say something in a voice of this pitch; gives the spoken reply."""
        events = []
        with self._session() as session:
            self.conversation_id = session.conversation_id
            await assist_pipeline.async_pipeline_from_audio_stream(
                self.hass,
                context=Context(user_id=self.user_id),
                event_callback=events.append,
                stt_metadata=METADATA,
                stt_stream=_stream(pcm(voice(pitch, **kwargs))),
                pipeline_id=self.pipeline_id,
                conversation_id=self.conversation_id,
                end_stage=end,
            )
        assert not [e for e in events if e.type == "error"], events
        self.deltas = [
            e.data["chat_log_delta"]["content"]
            for e in events
            if e.type == "intent-progress" and e.data.get("chat_log_delta", {}).get("content")
        ]
        ends = [e.data["intent_output"] for e in events if e.type == "intent-end"]
        if not ends:
            return ""
        assert ends[-1]["conversation_id"] == self.conversation_id
        return ends[-1]["response"]["speech"]["plain"]["speech"]

    def asks(self, question: str) -> None:
        """The satellite starts the conversation with a question (start_conversation)."""
        with (
            self._session() as session,
            conversation.async_get_chat_log(self.hass, session) as chat_log,
        ):
            self.conversation_id = session.conversation_id
            chat_log.async_add_assistant_content_without_tools(
                conversation.AssistantContent(agent_id="assist_satellite.kitchen", content=question)
            )


@pytest.fixture
async def target(hass: HomeAssistant) -> ChatAgent:
    return ChatAgent(hass)


@pytest.fixture(params=[True, False], ids=["as user", "without user"])
def set_user(request: pytest.FixtureRequest) -> bool:
    return request.param


@pytest.fixture
async def new_satellite(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry, target: ChatAgent, set_user: bool
):
    """Jan and Kasia enrolled, each with a Home Assistant user."""
    stack.enroll("jan", "Jan", JAN)
    stack.enroll("kasia", "Kasia", KASIA)
    for who in ("jan", "kasia"):
        hass.states.async_set(
            f"person.{who}", "home", {"user_id": f"user-{who}", "friendly_name": who.title()}
        )
    other = MockConfigEntry(domain="test_agent")
    other.add_to_hass(hass)
    conversation.async_set_agent(hass, other, target)
    await _setup(
        hass,
        entry,
        **{
            CONF_AGENT: other.entry_id,
            CONF_SET_USER: set_user,
            CONF_PEOPLE: {"jan": "person.jan", "kasia": "person.kasia"},
        },
    )
    assert await async_setup_component(hass, "assist_pipeline", {})
    pipeline = await hass.data[KEY_ASSIST_PIPELINE].pipeline_store.async_create_item(
        {
            "conversation_engine": AGENT,
            "conversation_language": "pl",
            "language": "pl",
            "name": "Test",
            "stt_engine": STT,
            "stt_language": "pl",
            "tts_engine": None,
            "tts_language": None,
            "tts_voice": None,
            "wake_word_entity": None,
            "wake_word_id": None,
        }
    )
    return lambda: Satellite(hass, pipeline.id)


@pytest.fixture
def satellite(new_satellite) -> Satellite:
    return new_satellite()


def _user(who: str, set_user: bool) -> str | None:
    return f"user-{who}" if set_user else None


async def test_recognized_speaker_is_answered(
    satellite: Satellite, target: ChatAgent, set_user: bool
) -> None:
    """Home Assistant 2026.11+: "Unauthorized" when the speaker's user continues the
    satellite's conversation, so the request must run in another one."""
    assert await satellite.says(JAN) == "answer 1"
    assert await satellite.says(JAN, seed=1) == "answer 2"

    first, second = target.inputs
    assert first.context.user_id == second.context.user_id == _user("jan", set_user)
    assert satellite.conversation_id not in (first.conversation_id, second.conversation_id)
    # the follow-up knows what was said before
    assert target.history == [[], [first.text, "answer 1"]]


async def test_people_do_not_continue_each_other(
    satellite: Satellite, target: ChatAgent, set_user: bool
) -> None:
    await satellite.says(JAN)
    assert await satellite.says(KASIA) == "answer 2"
    assert await satellite.says(JAN, seed=1) == "answer 3"

    jan, kasia, jan_again = target.inputs
    assert kasia.context.user_id == _user("kasia", set_user)
    assert jan.conversation_id == jan_again.conversation_id != kasia.conversation_id
    assert target.history[1] == []
    assert "answer 1" in target.history[2]
    assert "answer 2" not in target.history[2]


async def test_replies_still_stream(satellite: Satellite) -> None:
    """The reply reaches the listener of the pipeline while it is being written."""
    await satellite.says(JAN)
    assert satellite.deltas == ["answer 1"]
    await satellite.says(JAN)
    assert satellite.deltas == ["answer 2"]


async def test_unknown_voice_is_still_the_participant(
    hass: HomeAssistant, satellite: Satellite, target: ChatAgent, set_user: bool
) -> None:
    events = async_capture_events(hass, EVENT_IDENTIFIED)
    await satellite.says(JAN)
    assert await satellite.says(KASIA, **SHORT) == "answer 2"
    await hass.async_block_till_done()

    first, second = target.inputs
    assert second.extra_system_prompt == first.extra_system_prompt == "The person speaking is Jan."
    assert second.context.user_id == _user("jan", set_user)
    assert second.conversation_id == first.conversation_id
    assert [s.carried_over for s in target.speakers] == [False, True]
    assert target.speakers[1].person == "person.jan"
    # the event and the sensor report what was heard
    assert [e.data["speaker"] for e in events] == ["jan", None]
    assert hass.states.get(SENSOR).state == "unknown"


async def test_unknown_voice_follows_the_latest_speaker(
    satellite: Satellite, target: ChatAgent
) -> None:
    await satellite.says(JAN)
    await satellite.says(KASIA)
    await satellite.says(JAN, **SHORT)
    assert target.inputs[-1].extra_system_prompt == "The person speaking is Kasia."


async def test_request_the_agent_never_saw_counts(satellite: Satellite, target: ChatAgent) -> None:
    """Home Assistant handles many commands itself; who gave them is known all the same."""
    await satellite.says(JAN)
    await satellite.says(KASIA, end=assist_pipeline.PipelineStage.STT)
    await satellite.says(JAN, **SHORT)
    assert target.inputs[-1].extra_system_prompt == "The person speaking is Kasia."


async def test_unknown_voice_alone_stays_unknown(satellite: Satellite, target: ChatAgent) -> None:
    await satellite.says(JAN, **SHORT)
    assert target.speakers[-1].speaker is None
    assert target.inputs[-1].context.user_id is None
    assert target.inputs[-1].extra_system_prompt.startswith("You don't know who is speaking")


async def test_unknown_voice_after_the_conversation_ended(
    hass: HomeAssistant, satellite: Satellite, target: ChatAgent, freezer: FrozenDateTimeFactory
) -> None:
    await satellite.says(JAN)
    ended = satellite.conversation_id
    freezer.tick(chat_session.CONVERSATION_TIMEOUT * 2 + timedelta(seconds=2))
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    await satellite.says(JAN, **SHORT)
    assert satellite.conversation_id != ended
    assert target.speakers[-1].speaker is None
    assert target.inputs[-1].context.user_id is None
    assert target.history[-1] == []


async def test_unknown_voice_on_another_satellite_stays_unknown(
    new_satellite, target: ChatAgent
) -> None:
    await new_satellite().says(JAN)
    await new_satellite().says(JAN, **SHORT)
    assert target.speakers[-1].speaker is None
    assert target.inputs[-1].context.user_id is None


@pytest.mark.parametrize(
    ("participant", "speaker", "prompt"),
    [
        (KASIA, "kasia", "The person speaking is Kasia."),
        (JAN, None, "The person speaking is probably Kasia"),
    ],
)
async def test_voice_like_an_enrolled_one(
    satellite: Satellite, target: ChatAgent, participant: int, speaker: str | None, prompt: str
) -> None:
    """Probably the participant: it is them. Probably somebody else: it is not."""
    await satellite.says(participant)
    await satellite.says(340, seed=5)  # not certain, the closest is Kasia
    assert target.speakers[-1].speaker == speaker
    assert target.speakers[-1].probable == (None if speaker else "kasia")
    assert target.inputs[-1].extra_system_prompt.startswith(prompt)


async def test_enrollment_does_not_change_the_participant(
    hass: HomeAssistant, satellite: Satellite, target: ChatAgent, stack: Stack
) -> None:
    await satellite.says(JAN)
    await hass.services.async_call(
        DOMAIN, "start_enrollment", {"speaker": "kasia", "count": 1}, blocking=True
    )
    await satellite.says(KASIA, seconds=3)
    assert len(target.inputs) == 1  # a sample, not a request
    await satellite.says(JAN, **SHORT)
    assert target.inputs[-1].extra_system_prompt == "The person speaking is Jan."


async def test_question_of_the_satellite_is_known(satellite: Satellite, target: ChatAgent) -> None:
    """The satellite asks, the person says "yes": the agent must know the question."""
    satellite.asks(QUESTION)
    await satellite.says(JAN)
    await satellite.says(JAN)
    text = target.inputs[0].text
    # copied once, and nothing twice
    assert target.history == [[QUESTION], [QUESTION, text, "answer 1"]]


async def test_shared_part_is_known_to_everybody(satellite: Satellite, target: ChatAgent) -> None:
    await satellite.says(JAN)
    satellite.asks(QUESTION)
    await satellite.says(KASIA)
    await satellite.says(JAN)
    assert target.history[1] == [QUESTION]  # but not what Jan said
    assert target.history[2] == [target.inputs[0].text, "answer 1", QUESTION]


async def test_unrecognized_voices_do_not_continue_anybody(
    satellite: Satellite, target: ChatAgent
) -> None:
    await satellite.says(JAN, **SHORT)  # nobody was recognized yet
    await satellite.says(JAN)
    await satellite.says(340, seed=5)  # probably Kasia
    await satellite.says(340, seed=5)
    text = target.inputs[0].text
    assert target.history == [[], [], [], [text, "answer 3"]]


def _handled(how: str):
    """Home Assistant handles the request: a sentence trigger, or an intent it knows."""
    if how == "async_handle_sentence_triggers":
        reply = "light is on"
    else:
        reply = intent.IntentResponse(language="pl")
        reply.async_set_speech("light is on")
    return patch(f"homeassistant.components.conversation.{how}", return_value=reply)


@pytest.mark.parametrize("how", ["async_handle_sentence_triggers", "async_handle_intents"])
async def test_command_handled_by_home_assistant_is_known(
    hass: HomeAssistant, satellite: Satellite, target: ChatAgent, how: str
) -> None:
    pipelines = hass.data[KEY_ASSIST_PIPELINE].pipeline_store
    settings = pipelines.data[satellite.pipeline_id].to_json()
    settings.pop("id")

    async def prefer_local(value: bool) -> None:
        await pipelines.async_update_item(
            satellite.pipeline_id, {**settings, "prefer_local_intents": value}
        )

    await satellite.says(JAN)
    await prefer_local(True)
    with _handled(how):
        assert await satellite.says(JAN) == "light is on"
    await prefer_local(False)
    await satellite.says(KASIA)
    await satellite.says(JAN)
    text = target.inputs[0].text
    assert target.history[1] == [text, "light is on"]
    assert target.history[2] == [text, "answer 1", text, "light is on"]


async def test_command_is_known_after_a_failed_request(
    satellite: Satellite, target: ChatAgent
) -> None:
    await satellite.says(JAN)
    with _handled("async_handle_sentence_triggers"):
        await satellite.says(JAN)
    target.fail = RuntimeError("no answer")
    with pytest.raises(AssertionError):
        await satellite.says(JAN)
    target.fail = None
    await satellite.says(JAN)
    assert target.history[-1].count("light is on") == 1


async def test_logged_in_user_types_and_speaks_in_one_conversation(
    hass: HomeAssistant, satellite: Satellite, target: ChatAgent
) -> None:
    async def types(text: str) -> None:
        with satellite._session():
            CURRENT.set(None)
            await conversation.async_converse(
                hass,
                text,
                satellite.conversation_id,
                Context(user_id=satellite.user_id),
                language="pl",
                agent_id=AGENT,
            )

    satellite.user_id = "user-jan"
    await satellite.says(JAN)
    await types("typed")
    await satellite.says(JAN)
    text = target.inputs[0].text
    assert target.history == [[], [text, "answer 1"], [text, "answer 1", "typed", "answer 2"]]
    assert {i.context.user_id for i in target.inputs} == {"user-jan"}


@pytest.mark.parametrize("failure", [RuntimeError("secret"), asyncio.CancelledError(), None])
async def test_failed_request_stays_private(
    satellite: Satellite, target: ChatAgent, failure: BaseException | None
) -> None:
    """Home Assistant writes the error (or "no response") to the satellite's chat log."""
    if failure is None:
        target.reply = ""
        await satellite.says(JAN)
    else:
        target.fail = failure
        # the pipeline reports an error of the agent as an event, `says` as a failed assertion
        with pytest.raises((AssertionError, asyncio.CancelledError)):
            await satellite.says(JAN)
    target.fail = target.reply = None
    target.history.clear()
    satellite.asks(QUESTION)
    await satellite.says(KASIA)
    await satellite.says(JAN)
    assert target.history[0] == [QUESTION]
    assert target.history[1].count(QUESTION) == 1
    assert sum("secret" in (c or "") for c in target.history[1]) <= 1


async def test_reload_keeps_people_apart(
    hass: HomeAssistant, satellite: Satellite, target: ChatAgent, entry: MockConfigEntry
) -> None:
    await satellite.says(JAN)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    await satellite.says(KASIA)
    await satellite.says(JAN)
    assert target.history[1] == []
    assert target.history[2] == [target.inputs[0].text, "answer 1"]


async def test_own_conversation_id_is_forgotten_when_it_ends(
    hass: HomeAssistant, satellite: Satellite, target: ChatAgent, freezer: FrozenDateTimeFactory
) -> None:
    """Home Assistant uses an id chosen by the client again after the conversation ended."""
    satellite.conversation_id = "kitchen-tablet"
    await satellite.says(JAN)
    freezer.tick(chat_session.CONVERSATION_TIMEOUT * 2 + timedelta(seconds=2))
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    await satellite.says(JAN, **SHORT)
    assert satellite.conversation_id == "kitchen-tablet"
    assert target.speakers[-1].speaker is None
    assert target.inputs[-1].context.user_id is None
    assert not [key for key in hass.data[module._DATA] if key != "kitchen-tablet"]


async def test_expired_thread_gets_the_shared_part_again(
    hass: HomeAssistant, satellite: Satellite, target: ChatAgent, freezer: FrozenDateTimeFactory
) -> None:
    """Jan is quiet for long, Kasia keeps the satellite's conversation going."""
    satellite.asks(QUESTION)
    await satellite.says(JAN)
    for _ in range(4):
        freezer.tick(chat_session.CONVERSATION_TIMEOUT - timedelta(seconds=30))
        async_fire_time_changed(hass)
        await hass.async_block_till_done()
        await satellite.says(KASIA)
    await satellite.says(JAN)
    assert target.history[-1] == [QUESTION]


async def test_person_mapped_to_another_user_during_a_conversation(
    hass: HomeAssistant, satellite: Satellite, target: ChatAgent, set_user: bool
) -> None:
    await satellite.says(JAN)
    hass.states.async_set("person.jan", "home", {"user_id": "user-new", "friendly_name": "Jan"})
    assert await satellite.says(JAN) == "answer 2"
    assert target.inputs[-1].context.user_id == _user("new", set_user)
    hass.states.async_set("person.jan", "home", {"user_id": "user-newer", "friendly_name": "Jan"})
    assert await satellite.says(JAN, **SHORT) == "answer 3"
    assert target.inputs[-1].context.user_id == _user("newer", set_user)


async def test_thread_has_one_system_prompt(satellite: Satellite, target: ChatAgent) -> None:
    satellite.asks(QUESTION)
    await satellite.says(JAN)
    await satellite.says(JAN)
    assert [roles.count("system") for roles in target.roles] == [1, 1]


async def _phone_automation(hass: HomeAssistant, *before: dict) -> None:
    """Answers with the speaker, like "where is my phone" would ring that person's."""
    assert await async_setup_component(
        hass,
        "automation",
        {
            "automation": {
                "mode": "parallel",
                "triggers": {"trigger": "conversation", "command": FakeAsr.text},
                "actions": [
                    *before,
                    {"action": "speaker_id.get_speaker", "response_variable": "who"},
                    {
                        "set_conversation_response": "{{ who.speaker }} {{ who.person }} "
                        "{{ who.user_id }} {{ who.carried_over }} {{ who.probable }}"
                    },
                ],
            }
        },
    )
    await hass.async_block_till_done()


async def test_automation_knows_the_speaker(
    hass: HomeAssistant, satellite: Satellite, target: ChatAgent
) -> None:
    await _phone_automation(hass)
    assert await satellite.says(JAN, **SHORT) == "None None None False None"
    assert await satellite.says(JAN) == "jan person.jan user-jan False None"
    assert await satellite.says(KASIA, **SHORT) == "jan person.jan user-jan True None"
    assert await satellite.says(KASIA) == "kasia person.kasia user-kasia False None"
    assert target.inputs == []


async def test_automation_knows_its_own_speaker_when_two_talk(
    hass: HomeAssistant, new_satellite
) -> None:
    """Jan's automation is still busy when Kasia talks to another satellite."""
    await _phone_automation(hass, {"wait_for_trigger": {"trigger": "event", "event_type": "go_on"}})
    started = async_capture_events(hass, "automation_triggered")
    replies = []
    for number, pitch in enumerate((JAN, KASIA), start=1):
        replies.append(hass.async_create_task(new_satellite().says(pitch)))
        async with asyncio.timeout(5):
            while len(started) < number:
                await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)  # both wait for the event
    assert hass.states.get(SENSOR).attributes["speaker"] == "kasia"
    hass.bus.async_fire("go_on")
    assert [(await reply).split()[0] for reply in replies] == ["jan", "kasia"]


async def test_typed_command_has_no_speaker(
    hass: HomeAssistant, satellite: Satellite, set_user: bool
) -> None:
    """Nor the one who spoke last."""
    await _phone_automation(hass)
    await hass.async_create_task(satellite.says(JAN))  # in a task of its own, as satellites do
    result = await conversation.async_converse(hass, FakeAsr.text, None, Context())
    assert result.response.speech["plain"]["speech"] == "None None None False None"
    answer = await hass.services.async_call(
        DOMAIN, "get_speaker", blocking=True, return_response=True
    )
    assert answer["speaker"] is None
    assert answer["reason"] == "not spoken"
