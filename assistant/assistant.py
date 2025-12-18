import asyncio
import logging
import os
import uuid
import wave
import time
import json
from datetime import datetime
from typing import List, Tuple, Optional

import azure.cognitiveservices.speech as speechsdk  # retained; not used directly here
from azure.ai.voicelive.models import (
    RequestSession,
    ServerVad,
    AzureStandardVoice,
    InputAudioFormat,
    OutputAudioFormat,
    ServerEventType,
    UserMessageItem,
    Modality,
    RequestTextContentPart,
)

# Prefer relative import (package mode), fall back to absolute (script mode)
try:
    from .processor import AudioProcessor
except ImportError:
    from processor import AudioProcessor

logger = logging.getLogger("assistant.assistant")


class BasicVoiceAssistant:
    """
    - Single consumer of Azure Voice Live events
    - Emits transcript events via `out_events` for main.py to forward & persist
    - Per-session persistence to single JSON + TXT files
    - Starts by asking the target technology, then interviews on that tech
    """

    def __init__(self, connection, enable_local_playback: bool = False, wait_for_user_seconds: int = 10):
        self.connection = connection
        self.enable_local_playback = enable_local_playback
        self.audio_processor = AudioProcessor() if enable_local_playback else None

        self.audio_buffer: List[bytes] = []
        self.session_ready = False
        self.connection_closed = False

        # In-memory rolling list (legacy; kept)
        self.transcripts: List[dict] = []

        self.pause_before_next_q_s = float(os.getenv("PAUSE_BEFORE_NEXT_BOT_S", "1.0"))
        self.sample_rate_hz = int(os.getenv("WAV_SAMPLE_RATE", "16000"))

        self.azure_key, self.azure_region = self._get_speech_credentials()

        self._silence_task: Optional[asyncio.Task] = None
        self._silence_ms = int(os.getenv("VAD_SILENCE_MS", "600"))

        # Events for main.py
        self.out_events: "asyncio.Queue[dict]" = asyncio.Queue()

        # Optional legacy local persistence toggle
        self.persist_locally = os.getenv("ASSISTANT_PERSIST_LOCALLY", "0") == "1"

        # ---- Per-session persistence ----
        self.session_started_at_iso: Optional[str] = None
        self.session_entries: List[dict] = []  # {ts, role, text}
        self.session_file_json: Optional[str] = None
        self.session_file_txt: Optional[str] = None

        # ---- Turn control ----
        # auto     -> model proceeds naturally after each turn (default; preserves current behavior)
        # on_user  -> we explicitly ask next question only after final user transcript
        self.next_q_mode = os.getenv("NEXT_QUESTION_TRIGGER", "auto").lower()
        if self.next_q_mode not in {"auto", "on_user"}:
            self.next_q_mode = "auto"

        # ---- Technology selection ----
        self.awaiting_technology: bool = True
        self.selected_technology: Optional[str] = None

        # Recording files
        self.recording_file: Optional[str] = None        # bot audio (PCM)
        self.user_recording_file: Optional[str] = None   # user audio (PCM)

    async def start_session(self):
        try:
            voice_config = AzureStandardVoice(name="en-US-AvaNeural", type="azure-standard")
            turn_detection_config = ServerVad(
                threshold=0.5, prefix_padding_ms=300, silence_duration_ms=self._silence_ms
            )

            # English-only interviewer
            system_instructions = (
                "You are a professional technical interviewer.\n"
                "Ask ONE concise question when prompted by the system.\n"
                "Do NOT provide answers, hints, or explanations.\n"
                "Keep questions direct and focused.\n"
                "Always speak and respond in English only."
            )

            session_config = RequestSession(
                model="gpt-4o",
                modalities=[Modality.TEXT, Modality.AUDIO],
                instructions=system_instructions,
                voice=voice_config,
                input_audio_format=InputAudioFormat.PCM16,
                output_audio_format=OutputAudioFormat.PCM16,
                turn_detection=turn_detection_config,
                # Force English STT; translate any non-English speech to English
                input_audio_transcription={"model": "whisper-1", "language": "en", "translate": True},
            )
            await self.connection.session.update(session=session_config)
            self.session_ready = True

            # Prepare folders and files
            os.makedirs("data/recordings", exist_ok=True)
            os.makedirs("data/transcripts", exist_ok=True)

            unique_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + str(uuid.uuid4())
            self.recording_file = os.path.join("data/recordings", f"session_{unique_id}.pcm")
            self.user_recording_file = os.path.join("data/recordings", f"user_{unique_id}.pcm")

            self.session_file_json = os.path.join("data/transcripts", f"session_{unique_id}.json")
            self.session_file_txt = os.path.join("data/transcripts", f"session_{unique_id}.txt")
            self.session_started_at_iso = datetime.now().isoformat()

            if self.enable_local_playback and self.audio_processor:
                await self.audio_processor.start_playback()

            # Start processing events
            asyncio.create_task(self._process_events())

            # ---- First prompt: ask for technology ----
            await self._ask_technology()

            logger.info(
                f"Session started (silence_ms={self._silence_ms}, pause={self.pause_before_next_q_s}s, next_q_mode={self.next_q_mode})"
            )
        except Exception as e:
            logger.error(f"Error starting session: {e}")
            self.connection_closed = True

    async def process_audio_chunk(self, chunk: bytes):
        """Append user audio chunk to Azure Voice Live input buffer."""
        if self.session_ready and not self.connection_closed:
            try:
                await self.connection.input_audio_buffer.append(audio=chunk)
                self._start_silence_timer()
                if self.user_recording_file:
                    with open(self.user_recording_file, "ab") as f:
                        f.write(chunk)
            except Exception as e:
                logger.error(f"Error appending audio chunk: {e}")
                self.connection_closed = True

    async def get_response_audio(self) -> bytes:
        """Pop next bot audio chunk for playback."""
        return self.audio_buffer.pop(0) if self.audio_buffer else b""

    # ------------------------------------------------------------------
    # Core event loop: reliably emit bot and user transcripts
    # ------------------------------------------------------------------
    async def _process_events(self):
        """
        Handle bot audio, bot text (partial + final), and user STT (partial + final).
        Flush bot text on all finalization paths; if no deltas, extract from RESPONSE_DONE.
        """
        bot_text_buffer: List[str] = []

        # Delta types across SDK versions
        TEXT_DELTA = getattr(ServerEventType, "RESPONSE_TEXT_DELTA", None)
        AUDIO_TR_DELTA = getattr(ServerEventType, "RESPONSE_AUDIO_TRANSCRIPT_DELTA", None)

        # Done markers across SDK versions
        TEXT_DONE = getattr(ServerEventType, "RESPONSE_TEXT_DONE", None)
        AUDIO_TR_DONE = getattr(ServerEventType, "RESPONSE_AUDIO_TRANSCRIPT_DONE", None)
        RESPONSE_DONE = getattr(ServerEventType, "RESPONSE_DONE", None)
        RESPONSE_COMPLETED = getattr(ServerEventType, "RESPONSE_COMPLETED", None)

        async for event in self.connection:
            try:
                etype = getattr(event, "type", None)

                # ---- Bot audio streaming ----
                if etype == ServerEventType.RESPONSE_AUDIO_DELTA:
                    self.audio_buffer.append(event.delta)
                    if self.enable_local_playback and self.audio_processor:
                        await self.audio_processor.queue_audio(event.delta)
                    if self.recording_file:
                        with open(self.recording_file, "ab") as f:
                            f.write(event.delta)

                # ---- Bot text deltas ----
                elif TEXT_DELTA and etype == TEXT_DELTA:
                    delta_text = getattr(event, "delta", "")
                    if isinstance(delta_text, dict):
                        delta_text = delta_text.get("content", "") or delta_text.get("text", "")
                    if delta_text:
                        bot_text_buffer.append(delta_text)
                        await self.out_events.put({"type": "partial_transcript", "role": "bot", "text": delta_text})

                elif AUDIO_TR_DELTA and etype == AUDIO_TR_DELTA:
                    tr_text = getattr(event, "delta", "") or getattr(event, "text", "")
                    if isinstance(tr_text, dict):
                        tr_text = tr_text.get("content", "") or tr_text.get("text", "")
                    if tr_text:
                        bot_text_buffer.append(tr_text)
                        await self.out_events.put({"type": "partial_transcript", "role": "bot", "text": tr_text})

                # ---- Bot text finalized (per-channel) ----
                elif (TEXT_DONE and etype == TEXT_DONE) or (AUDIO_TR_DONE and etype == AUDIO_TR_DONE):
                    await self._flush_bot_text(bot_text_buffer)

                # ---- Final response (always occurs) ----
                elif (RESPONSE_DONE and etype == RESPONSE_DONE) or (RESPONSE_COMPLETED and etype == RESPONSE_COMPLETED):
                    if bot_text_buffer:
                        await self._flush_bot_text(bot_text_buffer)
                    else:
                        # Extract text from structured response when no deltas observed
                        extracted = self._extract_text_from_response(getattr(event, "response", None))
                        if extracted:
                            await self._emit_bot_final(extracted)

                # ---- User STT partial ----
                elif etype == ServerEventType.CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_DELTA:
                    partial_text = getattr(event, "text", "")
                    if partial_text:
                        await self.out_events.put({"type": "partial_transcript", "role": "user", "text": partial_text})

                # ---- User STT final ----
                elif etype == ServerEventType.CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_COMPLETED:
                    user_text = getattr(event, "transcript", None)
                    if user_text and hasattr(user_text, "text"):
                        user_text = user_text.text
                    if user_text:
                        await self._emit_user_final(user_text)

                        # Handle technology selection on the first user reply
                        if self.awaiting_technology and not self.selected_technology:
                            self.selected_technology = user_text.strip()
                            self.awaiting_technology = False
                            # Steer the model to the chosen tech
                            if self.next_q_mode == "on_user":
                                # Explicitly prompt the first tech-specific question
                                await self._ask_next_question(first_on_tech=True)
                            else:
                                # In auto mode, steer with a single instruction to stay on this tech
                                await self._inject_instruction_for_tech()

                        # If gating is enabled and we have already set the technology,
                        # explicitly ask the next question after each user answer.
                        elif self.next_q_mode == "on_user" and self.selected_technology:
                            await self._ask_next_question()

            except Exception as e:
                logger.exception(f"Error processing event: {e}")
                self.connection_closed = True
                break

    # ------------------------------------------------------------------
    # Emission & persistence helpers
    # ------------------------------------------------------------------
    async def _flush_bot_text(self, buf: List[str]):
        bot_text = "".join(buf).strip()
        buf.clear()
        if bot_text:
            await self._emit_bot_final(bot_text)
            await asyncio.sleep(self.pause_before_next_q_s)

    async def _emit_bot_final(self, text: str):
        # Legacy rolling list
        self.transcripts.append({"role": "bot", "text": text})
        # Notify main.py (it persists & forwards to UI)
        await self.out_events.put({"type": "transcript", "role": "bot", "text": text})
        logger.info(f"Bot: {text}")
        # Per-session store
        self._session_append({"role": "bot", "text": text})

        # Optional assistant-local persistence (legacy; unchanged)
        if self.persist_locally:
            self.save_transcripts_to_file()
            self.save_transcripts_as_text()

    async def _emit_user_final(self, text: str):
        self.transcripts.append({"role": "user", "text": text})
        await self.out_events.put({"type": "transcript", "role": "user", "text": text})
        logger.info(f"User: {text}")
        self._session_append({"role": "user", "text": text})

    def _extract_text_from_response(self, response) -> str:
        """
        Extract assistant text from Response.outputs[*].content[*].text,
        supporting both SDK objects and dict-like shapes.
        """
        try:
            outputs = None
            if hasattr(response, "outputs"):
                outputs = getattr(response, "outputs", None)
            else:
                asdict = response.as_dict() if hasattr(response, "as_dict") else (
                    response if isinstance(response, dict) else {}
                )
                outputs = asdict.get("outputs", [])
            texts: List[str] = []
            for out in outputs or []:
                content = getattr(out, "content", None) or (out.get("content", []) if isinstance(out, dict) else [])
                for part in content or []:
                    t = getattr(part, "text", None)
                    if not t and isinstance(part, dict):
                        t = part.get("text") or part.get("content") or ""
                    if t:
                        texts.append(t)
            return " ".join(texts).strip()
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Session-level persistence (one file per session)
    # ------------------------------------------------------------------
    def _session_append(self, entry: dict):
        ts = datetime.now().isoformat(timespec="seconds")
        enriched = {"ts": ts, **entry}
        self.session_entries.append(enriched)
        # Also write to session TXT for easy viewing
        if self.session_file_txt:
            try:
                with open(self.session_file_txt, "a", encoding="utf-8") as f:
                    f.write(f"{ts} {entry['role']}: {entry['text']}\n")
            except Exception as e:
                logger.warning(f"Failed to append session TXT: {e}")

    def _write_session_json(self):
        if not self.session_file_json or not self.session_started_at_iso:
            return
        try:
            ended_at = datetime.now().isoformat()
            payload = {
                "session_started_at": self.session_started_at_iso,
                "session_ended_at": ended_at,
                "technology": self.selected_technology,
                "entries": self.session_entries,
            }
            with open(self.session_file_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            logger.info(f"Session transcript written: {self.session_file_json}")
        except Exception as e:
            logger.warning(f"Failed to write session JSON: {e}")

    # ------------------------------------------------------------------
    # Conversation control helpers
    # ------------------------------------------------------------------
    async def _ask_technology(self):
        """First turn: ask which technology the user wants the interview on."""
        prompt = "Welcome! Which technology would you like to be interviewed on?"
        initial = UserMessageItem(content=[RequestTextContentPart(text=prompt)])
        await self.connection.conversation.item.create(item=initial)

    async def _inject_instruction_for_tech(self):
        """In 'auto' mode, steer the model to stay on the chosen technology."""
        if not self.selected_technology:
            return
        msg = (
            f"From now on, conduct the interview on '{self.selected_technology}'. "
            "Ask one concise question at a time."
        )
        steer = UserMessageItem(content=[RequestTextContentPart(text=msg)])
        await self.connection.conversation.item.create(item=steer)

    async def _ask_next_question(self, first_on_tech: bool = False):
        """
        In 'on_user' mode: explicitly instruct the next question after user answers.
        """
        if not self.selected_technology and not first_on_tech:
            return  # technology not chosen yet

        if first_on_tech and self.selected_technology:
            text = f"Start the interview and ask the first question on '{self.selected_technology}'."
        else:
            text = f"Ask the next interview question on '{self.selected_technology}'."

        item = UserMessageItem(content=[RequestTextContentPart(text=text)])
        await self.connection.conversation.item.create(item=item)

    # ------------------------------------------------------------------
    # Cleanup & utils
    # ------------------------------------------------------------------
    async def cleanup(self):
        self._cancel_silence_timer()
        if self.audio_processor:
            await self.audio_processor.cleanup()
        self.connection_closed = True

        # Convert audio artifacts for convenience
        self._convert_pcm_to_wav(self.recording_file)
        self._convert_pcm_to_wav(self.user_recording_file)

        # Persist single-file session transcript
        self._write_session_json()

        try:
            await self.connection.close()
            logger.info("VoiceLive connection closed.")
        except Exception as e:
            logger.error(f"Error closing connection: {e}")

    def _convert_pcm_to_wav(self, pcm_file: Optional[str]):
        try:
            if pcm_file and os.path.exists(pcm_file):
                wav_file = pcm_file.replace(".pcm", ".wav")
                with open(pcm_file, "rb") as pcm:
                    pcm_data = pcm.read()
                with wave.open(wav_file, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(self.sample_rate_hz)
                    wav.writeframes(pcm_data)
                logger.info(f"Converted PCM to WAV: {wav_file}")
        except Exception as e:
            logger.error(f"Error converting PCM to WAV: {e}")

    def _get_speech_credentials(self) -> Tuple[Optional[str], Optional[str]]:
        key = os.getenv("SPEECH_KEY") or os.getenv("AZURE_SPEECH_KEY")
        region = os.getenv("SPEECH_REGION") or os.getenv("AZURE_SPEECH_REGION") or os.getenv("AZURE_REGION")
        return key, region

    def _cancel_silence_timer(self):
        task = self._silence_task
        self._silence_task = None
        if task and not task.done():
            task.cancel()

    def _start_silence_timer(self):
        self._cancel_silence_timer()

        async def _wait_and_commit():
            try:
                await asyncio.sleep(self._silence_ms / 1000.0)
                await self.connection.input_audio_buffer.commit()
                logger.debug("Input audio buffer committed after silence.")
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.warning(f"commit() after silence failed: {e}")

        self._silence_task = asyncio.create_task(_wait_and_commit())

    # ---- legacy assistant-local persistence (unchanged) ----
    def save_transcripts_to_file(self, filename="data/transcripts/transcripts.json"):
        try:
            os.makedirs("data/transcripts", exist_ok=True)
            if not self.transcripts:
                return
            latest = self.transcripts[-1]
            existing: list = []
            if os.path.exists(filename):
                try:
                    with open(filename, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                        if isinstance(loaded, list):
                            existing = loaded
                except Exception:
                    existing = []
            if (
                existing
                and existing[-1].get("role") == latest.get("role")
                and existing[-1].get("text") == latest.get("text")
            ):
                return
            existing.append(latest)
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"Failed to update transcripts.json: {e}")

    def save_transcripts_as_text(self, filename="data/transcripts/transcripts.txt"):
        try:
            os.makedirs("data/transcripts", exist_ok=True)
            if not self.transcripts:
                return
            latest = self.transcripts[-1]
            line = f"{latest['role']}: {latest['text']}\n"
            append = True
            if os.path.exists(filename):
                try:
                    with open(filename, "rb") as f:
                        f.seek(0, os.SEEK_END)
                        sz = f.tell()
                        back = min(1024, sz)
                        f.seek(-back, os.SEEK_END)
                        tail = f.read().decode("utf-8", errors="ignore")
                        last_line = tail.strip().splitlines()[-1] if tail.strip().splitlines() else ""
                        if last_line == line.strip():
                            append = False
                except Exception:
                    append = True
            if append:
                with open(filename, "a", encoding="utf-8") as f:
                    f.write(line)
        except Exception as e:
            logger.warning(f"Failed to append transcripts.txt: {e}")