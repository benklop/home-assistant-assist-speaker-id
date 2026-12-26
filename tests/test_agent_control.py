"""The wrapper can control Home Assistant when the agent behind it can."""

from __future__ import annotations

from homeassistant.components import conversation
from homeassistant.core import HomeAssistant
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.speaker_id.const import CONF_AGENT, ENTITY_IDS

CONTROL = conversation.ConversationEntityFeature.CONTROL
LLM = "conversation.llm"


def features(hass: HomeAssistant) -> int:
    return hass.states.get(ENTITY_IDS["conversation"]).attributes["supported_features"]


@pytest.mark.parametrize("first", [True, False])
async def test_follows_the_agent(hass: HomeAssistant, entry: MockConfigEntry, first: bool) -> None:
    if first:
        hass.states.async_set(LLM, "unknown", {"supported_features": CONTROL})
    entry.add_to_hass(hass)
    hass.config_entries.async_update_entry(entry, options={**entry.options, CONF_AGENT: LLM})
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert features(hass) == (CONTROL if first else 0)

    hass.states.async_set(LLM, "unknown", {"supported_features": CONTROL})
    await hass.async_block_till_done()
    assert features(hass) == CONTROL

    hass.states.async_set(LLM, "unknown", {"supported_features": 0})
    await hass.async_block_till_done()
    assert features(hass) == 0

    hass.states.async_set(LLM, "unknown", {"supported_features": CONTROL})
    hass.states.async_remove(LLM)
    await hass.async_block_till_done()
    assert features(hass) == 0
