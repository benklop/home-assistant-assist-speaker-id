"""Talking to wyoming-speaker-id: Wyoming (describe, transcribe) and the HTTP API."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, AsyncIterator
import contextlib
from typing import Any

import aiohttp
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.event import Event
from wyoming.info import Describe, Info

SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2
SAMPLE_CHANNELS = 1
TIMEOUT = 10
# transcription: a dead host must not keep the user waiting (nor a frozen one)
CONNECT_TIMEOUT = 3
CLOSE_TIMEOUT = 0.5
WRITE_TIMEOUT = 3
ANSWER_TIMEOUT = 10


class SpeakerIdError(Exception):
    """The service is unreachable or answered with an error."""


class SpeakerIdClient:
    def __init__(
        self,
        session: aiohttp.ClientSession,
        host: str,
        port: int,
        api_port: int,
        token: str | None = None,
    ) -> None:
        self.session = session
        self.host = host
        self.port = port
        self.api_port = api_port
        self.token = token or None
        # the service did not hear the last utterance: its "last" is an earlier one
        self.missed_last = False

    # --- Wyoming ---

    @contextlib.asynccontextmanager
    async def _connect(self) -> AsyncIterator[AsyncTcpClient]:
        client = AsyncTcpClient(self.host, self.port)
        async with asyncio.timeout(CONNECT_TIMEOUT):
            await client.connect()
        try:
            yield client
        finally:
            # closing waits until everything is sent, which never happens to a dead host
            with contextlib.suppress(OSError):
                async with asyncio.timeout(CLOSE_TIMEOUT):
                    await client.disconnect()

    async def describe(self) -> Info:
        try:
            async with asyncio.timeout(TIMEOUT), self._connect() as client:
                await client.write_event(Describe().event())
                while True:
                    event = await client.read_event()
                    if event is None:
                        raise SpeakerIdError("connection closed during describe")
                    if Info.is_type(event.type):
                        return Info.from_event(event)
        except (OSError, EOFError) as err:
            raise SpeakerIdError(f"cannot connect to {self.host}:{self.port}: {err}") from err

    async def transcribe(
        self,
        language: str,
        stream: AsyncIterable[bytes],
        answer_timeout: float | None = None,
    ) -> tuple[str, dict[str, Any]] | None:
        """Text and the full transcript event data (with speaker fields); None if lost.

        The timeouts (an OSError) never interrupt the stream itself, so after a failure the
        caller can still read the rest of it.
        """
        async with self._connect() as client:

            async def write(event: Event) -> None:
                async with asyncio.timeout(WRITE_TIMEOUT):
                    await client.write_event(event)

            await write(Transcribe(language=language).event())
            await write(
                AudioStart(rate=SAMPLE_RATE, width=SAMPLE_WIDTH, channels=SAMPLE_CHANNELS).event()
            )
            async for audio in stream:
                await write(
                    AudioChunk(
                        rate=SAMPLE_RATE, width=SAMPLE_WIDTH, channels=SAMPLE_CHANNELS, audio=audio
                    ).event()
                )
            await write(AudioStop().event())
            async with asyncio.timeout(answer_timeout):
                while True:
                    event = await client.read_event()
                    if event is None or event.type == "error":
                        return None
                    if Transcript.is_type(event.type):
                        return Transcript.from_event(event).text, dict(event.data or {})

    # --- HTTP API ---

    async def last_audio(self) -> tuple[bytes, float]:
        """The last utterance as WAV and its age in seconds (LookupError: none recent)."""
        self.check_last()
        info = await self.api("GET", "last")
        wav = await self.api("GET", "last.wav", raw=True)
        return wav, float(info.get("age_seconds", 0.0))

    def check_last(self) -> None:
        if self.missed_last:
            raise LookupError("the service did not hear the last utterance")

    async def api(self, method: str, path: str, json: Any = None, raw: bool = False) -> Any:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        url = f"http://{self.host}:{self.api_port}/api/{path}"
        try:
            async with self.session.request(
                method, url, json=json, headers=headers, timeout=aiohttp.ClientTimeout(TIMEOUT)
            ) as resp:
                if resp.status == 404 and path.startswith("last"):
                    raise LookupError("no utterance in the last 10 minutes")
                if resp.status >= 400:
                    raise SpeakerIdError(f"{method} {path}: HTTP {resp.status} {await resp.text()}")
                return await resp.read() if raw else await resp.json()
        except (aiohttp.ClientError, TimeoutError) as err:
            raise SpeakerIdError(f"{method} {path}: {err}") from err
