"""Optional voice subsystem (spec 38). The FriendLM language core stays independently trained.

From scratch (no pretrained weights):
  read_wav / write_wav     16-bit PCM WAV via the stdlib `wave` module
  log_mel                  STFT + triangular mel filterbank (torch only)
  EnergyVAD                frame-energy voice activity detection with hysteresis and hang-over
  SpeechEncoder + CTC      trainable conv-subsampling + Transformer encoder with a CTC character head
                           (research interface; needs a transcribed speech dataset to be useful)
Optional PRETRAINED components (clearly labelled, never part of the language core), detected at runtime:
  faster_whisper (speech-to-text), sounddevice (microphone/speaker), silero_vad, openwakeword, pyttsx3 / kokoro
  (text-to-speech). If a component is missing the CLI says so; it never pretends to transcribe or speak.
"""
from __future__ import annotations

import importlib.util
import math
import wave
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

OPTIONAL = {"faster_whisper": "speech-to-text (pretrained Whisper weights)",
            "sounddevice": "microphone / speaker streaming", "silero_vad": "neural VAD (pretrained)",
            "openwakeword": "wake-word detection (pretrained)", "pyttsx3": "text-to-speech (OS voices)",
            "kokoro": "text-to-speech (pretrained)"}


def available_components() -> dict[str, bool]:
    return {k: importlib.util.find_spec(k) is not None for k in OPTIONAL}


def read_wav(path: Path) -> tuple[torch.Tensor, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        if sw != 2:
            raise ValueError("only 16-bit PCM WAV supported")
        x = torch.frombuffer(bytearray(w.readframes(n)), dtype=torch.int16).float() / 32768
    return x.reshape(-1, ch).mean(1), sr


def write_wav(path: Path, x: torch.Tensor, sr: int = 16000) -> None:
    pcm = (x.clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)


def mel_filterbank(n_mels: int, n_fft: int, sr: int) -> torch.Tensor:
    def hz2mel(f):
        return 2595 * math.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)
    mels = torch.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2)
    hz = torch.tensor([mel2hz(float(m)) for m in mels])
    bins = torch.floor((n_fft + 1) * hz / sr).long()
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for i in range(1, n_mels + 1):
        l, c, r = int(bins[i - 1]), int(bins[i]), int(bins[i + 1])
        for k in range(l, c):
            fb[i - 1, k] = (k - l) / max(1, c - l)
        for k in range(c, r):
            fb[i - 1, k] = (r - k) / max(1, r - c)
    return fb


def log_mel(x: torch.Tensor, sr: int = 16000, n_mels: int = 80, n_fft: int = 400, hop: int = 160) -> torch.Tensor:
    spec = torch.stft(x, n_fft, hop, window=torch.hann_window(n_fft), return_complex=True).abs() ** 2
    return torch.log(mel_filterbank(n_mels, n_fft, sr) @ spec + 1e-6)          # (n_mels, frames)


class EnergyVAD:
    """Frames are speech when energy exceeds noise_floor * ratio; hysteresis + hang-over avoid chattering."""

    def __init__(self, sr: int = 16000, frame_ms: int = 20, ratio: float = 3.0, hang: int = 8):
        self.frame, self.ratio, self.hang = int(sr * frame_ms / 1000), ratio, hang

    def segments(self, x: torch.Tensor) -> list[tuple[int, int]]:
        n = len(x) // self.frame
        if n == 0:
            return []
        e = x[: n * self.frame].reshape(n, self.frame).pow(2).mean(1)
        floor = torch.quantile(e, 0.1).clamp(min=1e-8)
        on, off = e > floor * self.ratio, e > floor * self.ratio * 0.5
        segs, start, quiet = [], None, 0
        for i in range(n):
            if start is None and on[i]:
                start, quiet = i, 0
            elif start is not None:
                quiet = 0 if off[i] else quiet + 1
                if quiet > self.hang:
                    segs.append((start * self.frame, (i - quiet + 1) * self.frame))
                    start = None
        if start is not None:
            segs.append((start * self.frame, n * self.frame))
        return segs


class SpeechEncoder(nn.Module):
    def __init__(self, n_mels: int = 80, d: int = 192, layers: int = 4, vocab: int = 30):
        super().__init__()
        self.sub = nn.Sequential(nn.Conv1d(n_mels, d, 3, 2, 1), nn.GELU(), nn.Conv1d(d, d, 3, 2, 1), nn.GELU())
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.ctc = nn.Linear(d, vocab)                       # blank = 0

    def forward(self, mel):                                  # mel (B, n_mels, T)
        return self.ctc(self.enc(self.sub(mel).transpose(1, 2)))

    def ctc_loss(self, mel, targets, target_lens):
        logp = F.log_softmax(self(mel), -1).transpose(0, 1)
        in_lens = torch.full((mel.shape[0],), logp.shape[0], dtype=torch.long)
        return F.ctc_loss(logp, targets, in_lens, target_lens, blank=0, zero_infinity=True)


def transcribe(path: Path) -> dict:
    """Speech-to-text with the OPTIONAL pretrained Whisper backend; returns an explicit error otherwise."""
    if not available_components()["faster_whisper"]:
        return {"error": "faster-whisper is not installed (pip install faster-whisper). FriendLM's own "
                         "SpeechEncoder is untrained, so no transcription is produced."}
    from faster_whisper import WhisperModel                 # pretrained, labelled as such
    segs, info = WhisperModel("small", compute_type="int8").transcribe(str(path))
    return {"text": " ".join(s.text for s in segs).strip(), "language": info.language,
            "component": "faster-whisper (PRETRAINED, not part of FriendLM)"}
