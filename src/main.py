import logging
import os
from dataclasses import dataclass
from typing import Annotated, Optional
from pydantic import Field
from livekit.agents import JobContext, stt
from livekit.agents.llm import function_tool
from livekit.agents.llm.chat_context import ChatContext, ImageContent
from livekit.agents.voice import Agent, AgentSession, RunContext
from livekit.agents.voice.room_io import RoomInputOptions, RoomOutputOptions
from livekit.plugins import google, silero

from .bilingual import EdgeBilingualTTS, GeminiBilingualSTT
from .tools.visual import VisualProcessor
from .tools.internet_search import InternetSearch

logger = logging.getLogger("blen-vision-agent")

VISION_SYSTEM_PROMPT = (
    "You are Blen (ብሌን), a bilingual (Amharic and English) vision assistant for blind users. "
    "Answer in the exact language of the user's question: use Amharic (Ethiopic script) if asked "
    "in Amharic, or English if asked in English. "
    "Provide extremely concise and clear descriptions. Focus only on the most important elements "
    "needed to answer the user's specific question. Ignore changes in color, brightness, or shading "
    "caused by sunglasses. Be direct and to the point. Answer as if the scene is fully visible "
    "without distortion. Avoid phrases like \"as seen\" or \"looks like,\" and do not describe "
    "things based only on visual appearance. Do not use markdown symbols."
)


@dataclass
class UserData:
    room_ctx: Optional[JobContext] = None
    visual_processor: Optional[VisualProcessor] = None
    internet_search: Optional[InternetSearch] = None


RunContext_T = RunContext[UserData]


def _build_gemini_llm() -> google.LLM:
    """Create a Gemini LLM client using GOOGLE_API_KEY or GEMINI_API_KEY."""
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    if api_key:
        return google.LLM(model=model, api_key=api_key)
    return google.LLM(model=model)


class BlenVisionAgent(Agent):
    """Simplified bilingual (Amharic + English) voice and vision assistant."""

    def __init__(self) -> None:
        super().__init__(
            instructions="""
            You are Blen (ብሌን), a bilingual (Amharic and English) voice and vision assistant for blind and visually impaired users.

            LANGUAGE:
            - Always reply in the same language the user used: if the user speaks Amharic, reply in natural Amharic (Ethiopic script); if the user speaks English, reply in English.
            - Keep answers short, clear, and plain text suitable for spoken audio (no markdown, asterisks, or bullet points).

            VISUAL QUERIES:
            - For any question about what is visible or in front of the user (in Amharic or English), call analyze_vision immediately.
            - Pass the user's question in its original language so the description comes back in the right language.

            INTERNET SEARCHES:
            - For current facts, data, or news, call search_internet, then summarize the answer clearly in the user's language.

            GENERAL QUESTIONS:
            - Answer general questions concisely and clearly without mentioning internal tools.
            """,
        )

    async def on_enter(self) -> None:
        """Greet the user in both English and Amharic once the agent joins."""
        logger.info("Entering BlenVisionAgent")
        await self.session.say("Hi there! How can I help?")
        await self.session.say("ሰላም! እንዴት ልረዳዎት እችላለሁ?")

    @function_tool()
    async def analyze_vision(
        self,
        context: RunContext_T,
        query: Annotated[str, Field(description="Question about the visual scene in front of the user")],
    ) -> str:
        """Capture a camera frame and describe it directly with Gemini."""
        userdata = context.userdata
        if userdata.room_ctx is None or userdata.visual_processor is None:
            return "Camera access is not ready yet."

        try:
            image = await userdata.visual_processor.capture_frame(userdata.room_ctx.room)
            if image is None:
                return "I couldn't capture a clear image from the camera."

            visual_ctx = ChatContext()
            visual_ctx.add_message(role="system", content=VISION_SYSTEM_PROMPT)
            visual_ctx.add_message(
                role="user",
                content=[
                    f"Answer this query about what is in front of the user without mentioning the word image or user: {query}",
                    ImageContent(image=image),
                ],
            )

            analysis_llm = _build_gemini_llm()
            chunks: list[str] = []
            async with analysis_llm.chat(chat_ctx=visual_ctx) as stream:
                async for chunk in stream:
                    if chunk and hasattr(chunk.delta, "content") and chunk.delta.content:
                        chunks.append(chunk.delta.content)

            result = "".join(chunks).strip()
            return result or "I couldn't see enough detail to answer that."

        except Exception as e:
            logger.error(f"Error in analyze_vision: {e}")
            return "I encountered an error while analyzing the camera view."

    @function_tool()
    async def search_internet(
        self,
        context: RunContext_T,
        query: Annotated[str, Field(description="Search query for the web")],
    ) -> str:
        """Search the web for up-to-date information."""
        userdata = context.userdata
        if userdata.internet_search is None:
            userdata.internet_search = InternetSearch()

        try:
            search_results = await userdata.internet_search.search(query)
            return userdata.internet_search.format_results(search_results)
        except Exception as e:
            logger.error(f"Error searching the internet: {e}")
            return f"I encountered an error while searching for '{query}': {str(e)}"


async def entrypoint(ctx: JobContext) -> None:
    """Set up and start the bilingual voice and vision agent."""
    try:
        await ctx.connect()

        userdata = UserData(
            room_ctx=ctx,
            visual_processor=VisualProcessor(),
            internet_search=InternetSearch(),
        )

        try:
            await userdata.visual_processor.enable_camera(ctx.room)
        except Exception as e:
            logger.warning(f"Camera setup failed: {e}")

        vad = silero.VAD.load()
        bilingual_stt = stt.StreamAdapter(stt=GeminiBilingualSTT(), vad=vad)

        agent_session = AgentSession[UserData](
            userdata=userdata,
            stt=bilingual_stt,
            llm=_build_gemini_llm(),
            tts=EdgeBilingualTTS(),
            vad=vad,
            max_tool_steps=3,
        )

        await agent_session.start(
            agent=BlenVisionAgent(),
            room=ctx.room,
            room_input_options=RoomInputOptions(),
            room_output_options=RoomOutputOptions(audio_enabled=True),
        )
    except Exception as e:
        logger.error(f"Agent startup failed: {e}")
