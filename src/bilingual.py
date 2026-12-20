"""Bilingual (Amharic + English) STT and TTS components for Blen Vision Assistant."""

from __future__ import annotations

import io
import logging
import os
import re
import wave
from typing import Any

import edge_tts
from google import genai
from google.genai import types
from livekit import rtc
from livekit.agents import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS, LanguageCode, stt, tts, utils
from livekit.agents.types import NOT_GIVEN, NotGivenOr

logger = logging.getLogger("bilingual-audio")

_ETHIOPIC_RE = re.compile(r"[\u1200-\u137F]")
_MARKDOWN_NOISE_RE = re.compile(r"[*`#_~]+")


def contains_amharic(text: str) -> bool:
    """Return True if text contains Ethiopic (Amharic) script characters."""
    return bool(_ETHIOPIC_RE.search(text))


def _frames_to_wav_bytes(buffer: utils.AudioBuffer) -> bytes:
    """Convert a LiveKit AudioBuffer into in-memory 16-bit PCM WAV bytes."""
    frame = rtc.combine_audio_frames(buffer)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(frame.num_channels)
        wav_file.setsampwidth(2)  # int16 PCM
        wav_file.setframerate(frame.sample_rate)
        wav_file.writeframes(bytes(frame.data))
    return buf.getvalue()


class GeminiBilingualSTT(stt.STT):
    """Speech-to-text using Gemini generateContent for Amharic and English."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=False,
                interim_results=False,
                offline_recognize=True,
            )
        )
        self._api_key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not self._api_key:
            raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY must be set for GeminiBilingualSTT.")

        self._model = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self._client = genai.Client(api_key=self._api_key)

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "google-gemini"

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        wav_bytes = _frames_to_wav_bytes(buffer)
        prompt = (
            "Transcribe the spoken words in this audio accurately in the exact language spoken "
            "(Amharic using Ethiopic script, or English). "
            "Output ONLY the transcription text with no commentary or quotes. "
            "If there is only silence or background noise with no speech, output an empty string."
        )

        response = await self._client.aio.models.generate_content(
            model=self._model,
            contents=[
                prompt,
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
            ],
        )

        transcript = (response.text or "").strip()
        if not transcript:
            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                request_id=utils.shortuuid(),
                alternatives=[],
            )

        detected_lang = "am-ET" if contains_amharic(transcript) else (
            language if language is not NOT_GIVEN else "en-US"
        )
        logger.info(f"STT ({detected_lang}): {transcript}")

        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=utils.shortuuid(),
            alternatives=[
                stt.SpeechData(
                    language=LanguageCode(detected_lang),
                    text=transcript,
                )
            ],
        )


class EdgeBilingualTTS(tts.TTS):
    """Text-to-speech using Microsoft Edge neural voices for Amharic and English."""

    def __init__(
        self,
        *,
        amharic_voice: str | None = None,
        english_voice: str | None = None,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=24000,
            num_channels=1,
        )
        self._amharic_voice = amharic_voice or os.environ.get("AMHARIC_TTS_VOICE", "am-ET-MekdesNeural")
        self._english_voice = english_voice or os.environ.get("ENGLISH_TTS_VOICE", "en-US-JennyNeural")

    @property
    def model(self) -> str:
        return f"{self._amharic_voice}+{self._english_voice}"

    @property
    def provider(self) -> str:
        return "edge-tts"

    def voice_for_text(self, text: str) -> str:
        """Choose the Amharic voice when Ethiopic characters appear, otherwise English."""
        return self._amharic_voice if contains_amharic(text) else self._english_voice

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> _EdgeChunkedStream:
        return _EdgeChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class _EdgeChunkedStream(tts.ChunkedStream):
    def __init__(
        self,
        *,
        tts: EdgeBilingualTTS,
        input_text: str,
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: EdgeBilingualTTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        clean_text = _MARKDOWN_NOISE_RE.sub("", self._input_text).strip()
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=24000,
            num_channels=1,
            mime_type="audio/mp3",
            stream=False,
        )

        if not clean_text:
            return

        voice = self._tts.voice_for_text(clean_text)
        communicate = edge_tts.Communicate(clean_text, voice)
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                output_emitter.push(chunk["data"])

        output_emitter.flush()
