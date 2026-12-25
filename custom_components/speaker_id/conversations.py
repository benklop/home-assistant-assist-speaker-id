"""Who takes part in a conversation, and each participant's own thread of it.

A voice satellite keeps one Home Assistant conversation for everything said to it within a
few minutes, whoever speaks. Two things are kept per such conversation:

- the last recognized voice: an unknown voice (too short, too quiet) in the same conversation
  is still that person;
- one inner conversation per person. Home Assistant 2026.11+ lets only one user use a
  conversation, and nobody should continue somebody else's.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
import inspect
from typing import Any

from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import current_chat_log
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import chat_session
from homeassistant.util.hass_dict import HassKey

from . import SpeakerIdConfigEntry, person_of
from .const import DOMAIN
from .speaker import SpeakerResult

# Home Assistant 2026.11+: a conversation belongs to the user of its first context
_OWNED = "context" in inspect.signature(chat_session.async_get_chat_session).parameters
# who answers in the chat log when the request does not reach the conversation agent
_LOCAL = (conversation.HOME_ASSISTANT_AGENT, "sentence_trigger")


@dataclass
class _Shared:
    """What is known about one conversation of a satellite."""

    participant: SpeakerResult | None = None
    # speaker and Home Assistant user -> id of their own conversation
    threads: dict[tuple[str, str | None], str] = field(default_factory=dict)


# lives as long as Home Assistant's conversations, also when the integration reloads
_DATA: HassKey[dict[str, _Shared]] = HassKey(f"{DOMAIN}_conversations")


def _shared(hass: HomeAssistant, session: chat_session.ChatSession) -> _Shared:
    conversations = hass.data.setdefault(_DATA, {})
    conversation_id = session.conversation_id
    if conversation_id not in conversations:
        conversations[conversation_id] = _Shared()
        session.async_on_cleanup(lambda: conversations.pop(conversation_id, None))
    return conversations[conversation_id]


def _for_everybody(content: list[Any]) -> Iterator[Any]:
    """Entries of the satellite's chat log that are not somebody's talk with the agent.

    Only what is known to be for everybody: the satellite's own words (start_conversation)
    and requests answered by Home Assistant itself. The rest (also an error, or a request
    without a reply) stays out.
    """
    turn: list[Any] = []

    def answered_locally() -> list[Any]:
        local = len(turn) > 1 and getattr(turn[-1], "agent_id", None) in _LOCAL
        return turn if local else []

    for entry in content:
        said_by = getattr(entry, "agent_id", None) or ""
        if entry.role == "user":
            yield from answered_locally()
            turn = [entry]
        elif said_by.startswith("assist_satellite."):
            yield from answered_locally()
            turn = []
            yield entry
        elif turn:
            turn.append(entry)
    yield from answered_locally()


def identify(
    hass: HomeAssistant, entry: SpeakerIdConfigEntry, result: SpeakerResult
) -> SpeakerResult:
    """The speaker for the rest of this pipeline run.

    A recognized voice is remembered as the conversation's participant. An unknown one is
    taken for that participant, unless it sounds like another enrolled person.
    """
    session = chat_session.current_session.get()
    if session is None or result.enrollment is not None:
        return result
    shared = _shared(hass, session)
    if result.speaker:
        shared.participant = result
        return result
    participant = shared.participant
    if participant is None or result.probable not in (None, participant.speaker):
        return result
    person, user_id = person_of(hass, entry, participant.speaker)  # may have changed since
    return replace(
        result,
        speaker=participant.speaker,
        name=participant.name,
        person=person,
        user_id=user_id,
        probable=None,
        probable_name=None,
        probable_person=None,
        probable_user_id=None,
        carried_over=True,
    )


async def async_converse(
    hass: HomeAssistant,
    user_input: conversation.ConversationInput,
    speaker: SpeakerResult | None,
    context: Context,
    agent_id: str,
    extra_system_prompt: str | None,
) -> conversation.ConversationResult:
    """Pass the request to the agent, in the speaker's own thread of the conversation.

    What everybody may know of the satellite's conversation is copied to the thread first.
    The reply still streams to the pipeline that opened the satellite's conversation. Voices
    that are not recognized have a thread too (one per probable person), so they do not
    continue anybody's either.

    Nothing changes for typed text and where somebody is logged in (the Assist dialog, the
    apps): that conversation is theirs, typed and spoken.
    """

    async def ask(conversation_id: str | None) -> conversation.ConversationResult:
        return await conversation.async_converse(
            hass,
            user_input.text,
            conversation_id,
            context,
            language=user_input.language,
            agent_id=agent_id,
            device_id=user_input.device_id,
            satellite_id=user_input.satellite_id,
            extra_system_prompt=extra_system_prompt,
        )

    outer_session = chat_session.current_session.get()
    if (
        speaker is None
        or user_input.context.user_id
        or outer_session is None
        or outer_session.conversation_id != user_input.conversation_id
    ):
        return await ask(user_input.conversation_id)

    who = speaker.speaker or f"?{speaker.probable or ''}"  # "?" is not allowed in a speaker id
    threads = _shared(hass, outer_session).threads
    thread = (who, context.user_id)
    outer = current_chat_log.get()
    if outer is not None and outer.conversation_id != user_input.conversation_id:
        outer = None
    owner: dict[str, Any] = {"context": context} if _OWNED else {}
    with (
        chat_session.async_get_chat_session(hass, threads.get(thread), **owner) as session,
        conversation.async_get_chat_log(
            hass, session, chat_log_delta_listener=outer.delta_listener if outer else None
        ) as chat_log,
    ):
        threads[thread] = session.conversation_id  # a new one when the old one expired
        if outer is not None:
            known = {id(entry) for entry in chat_log.content}
            chat_log.content.extend(
                entry for entry in _for_everybody(outer.content) if id(entry) not in known
            )
        result = await ask(session.conversation_id)
    # the pipeline goes on with the conversation it started
    return replace(result, conversation_id=user_input.conversation_id)
