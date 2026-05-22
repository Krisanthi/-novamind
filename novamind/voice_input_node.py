#!/usr/bin/env python3
"""ROS 2 Voice Input Node for NovaMind.

Captures audio from the microphone, transcribes it using OpenAI Whisper,
and publishes recognized voice commands. Supports continuous listening
and push-to-talk modes.

Copyright 2026 NovaMind Project. All rights reserved.
"""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Bool, String

try:
    import sounddevice as sd
except OSError as _sd_err:
    sd = None  # type: ignore[assignment]
    _SD_IMPORT_ERROR: Optional[str] = str(_sd_err)
else:
    _SD_IMPORT_ERROR = None

try:
    import whisper  # openai-whisper
except ImportError:
    whisper = None  # type: ignore[assignment]


class VoiceInputNode(Node):
    """ROS 2 node that records microphone audio and publishes transcribed text.

    Attributes:
        _whisper_model: Cached Whisper model instance.
        _ptt_active: Whether push-to-talk is currently activated.
        _recording_lock: Thread lock guarding concurrent recording attempts.
    """

    def __init__(self) -> None:
        """Initialize the VoiceInputNode with parameters, publishers, and subscriptions."""
        super().__init__("voice_input")

        # ── Declare parameters ──────────────────────────────────────────
        self.declare_parameter("sample_rate", 16000)
        self.declare_parameter("record_duration", 5.0)
        self.declare_parameter("whisper_model", "base")
        self.declare_parameter("language", "en")
        self.declare_parameter("device_index", -1)
        self.declare_parameter("activation_phrase", "hey nova")

        self._sample_rate: int = (
            self.get_parameter("sample_rate").get_parameter_value().integer_value
        )
        self._record_duration: float = (
            self.get_parameter("record_duration").get_parameter_value().double_value
        )
        self._whisper_model_name: str = (
            self.get_parameter("whisper_model").get_parameter_value().string_value
        )
        self._language: str = (
            self.get_parameter("language").get_parameter_value().string_value
        )
        self._device_index_param: int = (
            self.get_parameter("device_index").get_parameter_value().integer_value
        )
        self._activation_phrase: str = (
            self.get_parameter("activation_phrase").get_parameter_value().string_value.lower()
        )

        # Resolve device index: -1 means use the system default
        self._device_index: Optional[int] = (
            None if self._device_index_param == -1 else self._device_index_param
        )

        # ── Internal state ──────────────────────────────────────────────
        self._ptt_active: bool = False
        self._recording_lock: threading.Lock = threading.Lock()
        self._whisper_model: object = None  # lazy-loaded

        # ── Load Whisper model ──────────────────────────────────────────
        self._load_whisper_model()

        # ── Verify sounddevice availability ─────────────────────────────
        if sd is None:
            self.get_logger().error(
                f"sounddevice could not be imported: {_SD_IMPORT_ERROR}. "
                "Audio recording will not function."
            )

        # ── Publisher ───────────────────────────────────────────────────
        self._pub_voice_command = self.create_publisher(String, "/voice_command", 10)

        # ── Subscriptions ───────────────────────────────────────────────
        self._sub_ptt = self.create_subscription(
            Bool, "/ptt_trigger", self._ptt_callback, 10
        )

        # ── Timer for continuous recording ──────────────────────────────
        self._timer = self.create_timer(self._record_duration, self._timer_callback)

        self.get_logger().info(
            f"VoiceInputNode initialized — model={self._whisper_model_name}, "
            f"rate={self._sample_rate}Hz, duration={self._record_duration}s, "
            f"device={'default' if self._device_index is None else self._device_index}, "
            f"activation_phrase='{self._activation_phrase}'"
        )

    # ── Whisper model management ────────────────────────────────────────

    def _load_whisper_model(self) -> None:
        """Load and cache the OpenAI Whisper model.

        If the ``whisper`` package is not installed the node will log an error
        and leave ``_whisper_model`` as *None*; transcription calls will return
        empty strings.
        """
        if whisper is None:
            self.get_logger().error(
                "openai-whisper is not installed. Transcription is disabled. "
                "Install with: pip install openai-whisper"
            )
            return

        try:
            self.get_logger().info(
                f"Loading Whisper model '{self._whisper_model_name}' …"
            )
            self._whisper_model = whisper.load_model(self._whisper_model_name)
            self.get_logger().info("Whisper model loaded successfully.")
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"Failed to load Whisper model: {exc}")
            self._whisper_model = None

    # ── Audio recording ─────────────────────────────────────────────────

    def _record_audio(self) -> np.ndarray:
        """Record audio from the microphone for the configured duration.

        Returns:
            A 1-D float32 numpy array of shape ``(num_samples,)`` containing
            the recorded PCM data normalised to the range [-1, 1].
            Returns an empty array on failure.
        """
        if sd is None:
            self.get_logger().warning("sounddevice unavailable — skipping recording.")
            return np.array([], dtype=np.float32)

        num_samples: int = int(self._sample_rate * self._record_duration)

        try:
            self.get_logger().debug(
                f"Recording {self._record_duration}s of audio at {self._sample_rate}Hz …"
            )
            audio: np.ndarray = sd.rec(
                frames=num_samples,
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
                device=self._device_index,
            )
            sd.wait()  # block until recording completes
            audio = audio.flatten()
            self.get_logger().debug(
                f"Recording complete — {audio.shape[0]} samples captured."
            )
            return audio
        except sd.PortAudioError as exc:
            self.get_logger().error(f"PortAudio error during recording: {exc}")
            return np.array([], dtype=np.float32)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"Unexpected error during recording: {exc}")
            return np.array([], dtype=np.float32)

    # ── Transcription ───────────────────────────────────────────────────

    def _transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a numpy audio buffer into text using Whisper.

        Args:
            audio: 1-D float32 numpy array of recorded PCM samples.

        Returns:
            The transcribed text string, or an empty string if transcription
            failed or the Whisper model is not loaded.
        """
        if self._whisper_model is None:
            self.get_logger().warning(
                "Whisper model not loaded — cannot transcribe."
            )
            return ""

        if audio.size == 0:
            return ""

        try:
            # Whisper expects float32 numpy array sampled at 16 kHz.
            # If our sample rate differs, resample using Whisper's utility.
            if self._sample_rate != 16000:
                audio = whisper.audio.resample(audio, self._sample_rate, 16000)

            # Pad/trim to 30 s as Whisper expects
            audio_padded = whisper.pad_or_trim(audio)
            mel = whisper.log_mel_spectrogram(audio_padded).to(
                self._whisper_model.device  # type: ignore[union-attr]
            )
            options = whisper.DecodingOptions(
                language=self._language, fp16=False
            )
            result = whisper.decode(self._whisper_model, mel, options)  # type: ignore[arg-type]
            text: str = result.text.strip()  # type: ignore[union-attr]
            self.get_logger().debug(f"Transcription result: '{text}'")
            return text
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"Transcription error: {exc}")
            return ""

    # ── Filtering ───────────────────────────────────────────────────────

    @staticmethod
    def _is_valid_transcription(text: str) -> bool:
        """Return True if *text* passes minimum quality filters.

        Args:
            text: Candidate transcription string.

        Returns:
            True when the stripped text has at least 3 characters.
        """
        return len(text.strip()) >= 3

    # ── Callbacks ───────────────────────────────────────────────────────

    def _ptt_callback(self, msg: Bool) -> None:
        """Handle push-to-talk trigger messages.

        When a True message is received, a single recording-transcription
        cycle is triggered immediately regardless of the continuous timer.

        Args:
            msg: A ``std_msgs/Bool`` message. ``True`` activates PTT.
        """
        if msg.data:
            self.get_logger().info("Push-to-talk activated.")
            self._ptt_active = True
            self._process_audio_cycle()
            self._ptt_active = False
        else:
            self.get_logger().debug("Push-to-talk released.")
            self._ptt_active = False

    def _timer_callback(self) -> None:
        """Timer callback that triggers a recording-transcription cycle.

        Skipped if a push-to-talk cycle is already in progress (guarded by
        ``_recording_lock``).
        """
        if self._ptt_active:
            return
        self._process_audio_cycle()

    def _process_audio_cycle(self) -> None:
        """Execute one full record → transcribe → publish cycle.

        Thread-safe: only one cycle can run at a time.
        """
        if not self._recording_lock.acquire(blocking=False):
            self.get_logger().debug("Recording already in progress — skipping cycle.")
            return

        try:
            audio: np.ndarray = self._record_audio()
            if audio.size == 0:
                return

            text: str = self._transcribe(audio)
            if not self._is_valid_transcription(text):
                self.get_logger().debug(
                    f"Transcription filtered (too short or empty): '{text}'"
                )
                return

            # Check for activation phrase if configured
            if self._activation_phrase:
                lower_text: str = text.lower()
                if not lower_text.startswith(self._activation_phrase):
                    self.get_logger().debug(
                        f"Activation phrase not detected in: '{text}'"
                    )
                    # Still publish — the activation_phrase check is advisory.
                    # Downstream nodes can implement their own gating logic.

            msg = String()
            msg.data = text
            self._pub_voice_command.publish(msg)
            self.get_logger().info(f"Published voice command: '{text}'")
        finally:
            self._recording_lock.release()


def main(args: list[str] | None = None) -> None:
    """Entry point for the voice_input node.

    Args:
        args: Command-line arguments forwarded to ``rclpy.init``.
    """
    rclpy.init(args=args)
    node = VoiceInputNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("KeyboardInterrupt received — shutting down.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
