import asyncio
import queue
import threading
import pyaudio
import logging

logger = logging.getLogger(__name__)


class AudioProcessor:
    def __init__(self):
        self.audio = pyaudio.PyAudio()
        self.format = pyaudio.paInt16
        self.channels = 1
        self.rate = 24000
        self.chunk_size = 1024
        self.output_stream = None
        self.is_playing = False
        self.audio_queue = queue.Queue()
        self.playback_thread = None

    async def start_playback(self):
        if self.is_playing:
            return
        self.is_playing = True
        try:
            self.output_stream = self.audio.open(
                format=self.format,
                channels=self.channels,
                rate=self.rate,
                output=True,
                frames_per_buffer=self.chunk_size,
            )
            self.playback_thread = threading.Thread(target=self._playback_audio_thread)
            self.playback_thread.daemon = True
            self.playback_thread.start()
            logger.info("Audio playback started")
        except Exception as e:
            logger.error(f"Failed to start playback: {e}")
            self.is_playing = False

    def _playback_audio_thread(self):
        while self.is_playing:
            try:
                audio_data = self.audio_queue.get(timeout=0.1)
                if audio_data and self.output_stream:
                    self.output_stream.write(audio_data)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Playback error: {e}")
                break

    async def queue_audio(self, audio_data: bytes):
        if self.is_playing:
            self.audio_queue.put(audio_data)

    async def stop_playback(self):
        if not self.is_playing:
            return
        self.is_playing = False
        if self.output_stream:
            self.output_stream.stop_stream()
            self.output_stream.close()
            self.output_stream = None
        if self.playback_thread:
            self.playback_thread.join(timeout=1.0)

        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                continue
        logger.info("Audio playback stopped")

    async def cleanup(self):
        await self.stop_playback()
        self.audio.terminate()
        logger.info("Audio processor cleaned up")