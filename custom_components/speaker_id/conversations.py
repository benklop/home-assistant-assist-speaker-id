"""Who takes part in a conversation, and each participant's own thread of it.

A voice satellite keeps one Home Assistant conversation for everything said to it within a
few minutes, whoever speaks. Two things are kept per such conversation:

- the last recognized voice: an unknown voice (too short, too quiet) in the same conversation
  is still that person;
- one inner conversation per person. Home Assistant 2026.11+ lets only one user use a
  conversation, and nobody should continue somebody else's.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import inspect
from typing import Any

from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import current_chat_log
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import chat_session

from .speaker import SpeakerResult

# conversations remembered at the same time (Home Assistant drops idle ones after 5 minutes)
MAX_CONVERSATIONS = 64
# Home Assistant 2026.11+: a conversation belongs to the user of its first context
_OWNED = "context" in inspect.signature(chat_session.async_get_chat_session).parameters


@dataclass
class _Thread:
    conversation_id: str | None = None
    seen: int = 0  # entries of the satellite's chat log already copied to this thread


@dataclass
class _Shared:
    """What is known about one conversation of a satellite."""

    participant: SpeakerResult | None = None
    threads: dict[tuple[str, str | None], _Thread] = field(default_factory=dict)
    # entries of the shared chat log that belong to somebody's own thread
    private: set[int] = field(default_factory=set)


class Conversations:
    def __init__(self) -> None:
        self._shared: dict[str, _Shared] = {}

    def _get(self, conversation_id: str) -> _Shared:
        shared = self._shared.pop(conversation_id, None) or _Shared()
        self._shared[conversation_id] = shared  # the most recently used last
        while len(self._shared) > MAX_CONVERSATIONS:
            self._shared.pop(next(iter(self._shared)))
        return shared

    def identify(self, result: SpeakerResult) -> SpeakerResult:
        """The speaker for the rest of this pipeline run.

        A recognized voice is remembered as the conversation's participant. An unknown one is
        taken for that participant, unless it sounds like another enrolled person.
        """
        session = chat_session.current_session.get()
        if session is None or result.enrollment is not None:
            return result
        shared = self._get(session.conversation_id)
        if result.speaker:
            shared.participant = result
            return result
        participant = shared.participant
        if participant is None or result.probable not in (None, participant.speaker):
            return result
        return replace(
            result,
            speaker=participant.speaker,
            name=participant.name,
            person=participant.person,
            user_id=participant.user_id,
            probable=None,
            probable_name=None,
            probable_person=None,
            probable_user_id=None,
            carried_over=True,
        )

    async def converse(
        self,
        hass: HomeAssistant,
        user_input: conversation.ConversationInput,
        speaker: str,
        context: Context,
        agent_id: str,
        extra_system_prompt: str | None,
    ) -> conversation.ConversationResult:
        """Pass the request to the agent in the speaker's own thread of the conversation.

        What was said in the shared conversation and answered there (a question the satellite
        asked, a command Home Assistant handled itself) is copied to the thread first. The
        reply still streams to the pipeline that opened the shared conversation.
        """
        shared = self._get(user_input.conversation_id)
        thread = shared.threads.setdefault((speaker, context.user_id), _Thread())
        outer = current_chat_log.get()
        if outer is not None and outer.conversation_id != user_input.conversation_id:
            outer = None
        owner: dict[str, Any] = {"context": context} if _OWNED else {}
        with (
            chat_session.async_get_chat_session(hass, thread.conversation_id, **owner) as session,
            conversation.async_get_chat_log(
                hass,
                session,
                chat_log_delta_listener=outer.delta_listener if outer else None,
            ) as chat_log,
        ):
            if session.conversation_id != thread.conversation_id:  # new, or the old one expired
                thread.conversation_id = session.conversation_id
                thread.seen = 0
            if outer is not None:
                request = len(outer.content) - 1  # the last entry is this request
                chat_log.content.extend(
                    entry
                    for index, entry in enumerate(outer.content[:request])
                    if index >= thread.seen
                    and index not in shared.private
                    and entry.role != "system"
                )
                shared.private.add(request)
                thread.seen = request + 1
            result = await conversation.async_converse(
                hass,
                user_input.text,
                session.conversation_id,
                context,
                language=user_input.language,
                agent_id=agent_id,
                device_id=user_input.device_id,
                satellite_id=user_input.satellite_id,
                extra_system_prompt=extra_system_prompt,
            )
        speech = result.response.speech.get("plain", {}).get("speech")
        if outer is not None and speech:
            # the reply belongs to the request, but nobody else's thread gets it
            shared.private.add(len(outer.content))
            outer.async_add_assistant_content_without_tools(
                conversation.AssistantContent(agent_id=agent_id, content=speech)
            )
        # the pipeline goes on with the conversation it started
        return replace(result, conversation_id=user_input.conversation_id)
