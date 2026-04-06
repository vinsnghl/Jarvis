import os
import json
import time
import struct
import wave
import tempfile
import pyaudio
from datetime import datetime
from pathlib import Path

import whisper
from openai import OpenAI
import pygame
from dotenv import load_dotenv

load_dotenv(override=True)

OPENAI_KEY = os.environ["OPENAI_KEY"]

SESSION_TIMEOUT = 30          # seconds of silence before session resets
SAMPLE_RATE = 16000
CHUNK = 512
SILENCE_THRESHOLD = 600       # amplitude to detect speech
SPEECH_SILENCE_DURATION = 1.5 # seconds of silence to end a phrase
WAKE_CHUNK_SECONDS = 2        # how many seconds to sample when checking for wake word

client = OpenAI(api_key=OPENAI_KEY)

SYSTEM_PROMPT = (
    "You are Jarvis, an advanced AI assistant modeled after the AI from Iron Man. "
    "You are intelligent, helpful, and occasionally use dry wit. "
    "Keep responses conversational and concise — this is a voice interface."
)


class Jarvis:
    def __init__(self):
        self.active = False
        self.last_speech_time = None
        self.conversation = []
        self.sessions_dir = Path("conversations")
        self.sessions_dir.mkdir(exist_ok=True)
        self.current_session_id = None

        print("Loading wake word model (first run downloads ~75MB)...")
        self.wake_model = whisper.load_model("tiny")
        print("Ready. Say 'Jarvis' to begin.\n")

        pygame.mixer.init()

    # ------------------------------------------------------------------
    # Audio helpers
    # ------------------------------------------------------------------

    def _open_stream(self):
        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK
        )
        return p, stream

    def _frames_to_wav(self, frames):
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        wf = wave.open(tmp.name, "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b"".join(frames))
        wf.close()
        return tmp.name

    # ------------------------------------------------------------------
    # Wake word detection
    # ------------------------------------------------------------------

    def listen_for_wake_word(self):
        """
        Block until 'jarvis' is heard.
        Only runs Whisper when actual speech is detected (fast, low CPU).
        """
        p, stream = self._open_stream()
        frames = []
        silent_chunks = 0
        got_speech = False
        # Stop collecting after 1s of silence following speech
        max_silent_chunks = int(SAMPLE_RATE / CHUNK * 1.0)

        try:
            while True:
                data = stream.read(CHUNK, exception_on_overflow=False)
                samples = struct.unpack(f"{CHUNK}h", data)
                amplitude = max(abs(s) for s in samples)

                if amplitude > SILENCE_THRESHOLD:
                    got_speech = True
                    frames.append(data)
                    silent_chunks = 0
                elif got_speech:
                    frames.append(data)
                    silent_chunks += 1
                    if silent_chunks > max_silent_chunks:
                        # We have a speech segment — check for wake word
                        wav_path = self._frames_to_wav(frames)
                        result = self.wake_model.transcribe(
                            wav_path, language="en", fp16=False
                        )
                        os.unlink(wav_path)

                        if "jarvis" in result["text"].lower():
                            return

                        # Not the wake word — reset and keep listening
                        frames = []
                        got_speech = False
                        silent_chunks = 0
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

    # ------------------------------------------------------------------
    # Speech input
    # ------------------------------------------------------------------

    def listen_for_speech(self):
        """
        Records until silence after speech, or SESSION_TIMEOUT if nothing is said.
        Returns path to a WAV file, or None on timeout.
        """
        p, stream = self._open_stream()
        frames = []
        silent_chunks = 0
        max_silent_chunks = int(SAMPLE_RATE / CHUNK * SPEECH_SILENCE_DURATION)
        got_speech = False
        wait_start = time.time()

        try:
            while True:
                data = stream.read(CHUNK, exception_on_overflow=False)
                samples = struct.unpack(f"{CHUNK}h", data)
                amplitude = max(abs(s) for s in samples)

                if amplitude > SILENCE_THRESHOLD:
                    got_speech = True
                    frames.append(data)
                    silent_chunks = 0
                    self.last_speech_time = time.time()
                elif got_speech:
                    frames.append(data)
                    silent_chunks += 1
                    if silent_chunks > max_silent_chunks:
                        break  # phrase ended
                else:
                    if time.time() - wait_start > SESSION_TIMEOUT:
                        return None  # timed out waiting for speech
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

        return self._frames_to_wav(frames) if frames else None

    def transcribe(self, audio_path):
        with open(audio_path, "rb") as f:
            result = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                language="en"
            )
        os.unlink(audio_path)
        return result.text.strip()

    # ------------------------------------------------------------------
    # Speech output
    # ------------------------------------------------------------------

    def speak(self, text):
        print(f"Jarvis: {text}")
        response = client.audio.speech.create(
            model="tts-1",
            voice="onyx",
            input=text
        )
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(response.content)
            tmp_path = f.name

        pygame.mixer.music.load(tmp_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.05)

        os.unlink(tmp_path)

    # ------------------------------------------------------------------
    # ChatGPT
    # ------------------------------------------------------------------

    def chat(self, user_message):
        self.conversation.append({"role": "user", "content": user_message})

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                *self.conversation
            ]
        )

        reply = response.choices[0].message.content
        self.conversation.append({"role": "assistant", "content": reply})
        return reply

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def start_session(self):
        self.active = True
        self.conversation = []
        self.current_session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.last_speech_time = time.time()

    def end_session(self):
        if self.conversation:
            path = self.sessions_dir / f"{self.current_session_id}.json"
            with open(path, "w") as f:
                json.dump({
                    "session_id": self.current_session_id,
                    "timestamp": datetime.now().isoformat(),
                    "messages": self.conversation
                }, f, indent=2)
            print(f"[Session saved → {path}]")

        self.active = False
        self.conversation = []
        print("[Session ended — say 'Jarvis' to start again]\n")

    # ------------------------------------------------------------------
    # Main loops
    # ------------------------------------------------------------------

    def active_conversation_loop(self):
        while True:
            audio_path = self.listen_for_speech()

            if audio_path is None:
                self.end_session()
                return

            text = self.transcribe(audio_path)
            if not text:
                continue

            print(f"You: {text}")
            reply = self.chat(text)
            self.speak(reply)

    def run(self):
        try:
            while True:
                print("Listening for 'Jarvis'...")
                self.listen_for_wake_word()

                print("[Wake word detected]")
                self.start_session()
                self.speak("Yes? How can I help?")
                self.active_conversation_loop()

        except KeyboardInterrupt:
            print("\nShutting down...")
            if self.active:
                self.end_session()


if __name__ == "__main__":
    Jarvis().run()
