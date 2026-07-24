from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import dubcore.prosody as prosody
from dubcore.models import Emphasis, Pause, PerformanceProfile, Transcript


def _profile(**updates) -> PerformanceProfile:
    values = {
        "duration_ms": 1000,
        "relative_f0_st": [0.0],
        "relative_energy_db": [0.0],
        "f0_confidence": [0.8],
        "speech_mask_confidence": [0.9],
        "pauses": [],
        "emphasis": [],
        "voiced_ratio": 0.8,
        "voiced_duration_ms": 800,
        "speech_rate": 3.0,
        "intensity": 0.5,
        "terminal_contour": "level",
        "delivery_label": "neutral",
    }
    values.update(updates)
    return PerformanceProfile(**values)


def test_pitch_librosa_fallback_and_autocorrelation(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    librosa = ModuleType("librosa")
    librosa.pyin = lambda *args, **kwargs: (
        np.array([100.0, np.nan]),
        None,
        np.array([0.9, 0.1]),
    )
    monkeypatch.setitem(sys.modules, "librosa", librosa)
    pitch, confidence, extractor = prosody._pitch(
        np.ones(800, dtype=np.float32),
        16000,
        640,
        160,
        prefer_neural=True,
    )
    assert extractor == "librosa.pyin"
    assert pitch[0] == 100
    assert confidence.tolist() == [0.9, 0.1]

    frames = prosody._frames(np.zeros(10), 20, 10)
    assert frames.shape == (1, 20)
    assert np.isnan(prosody._autocorrelation_f0(frames, 16000)).all()


def test_silero_speech_probabilities(monkeypatch) -> None:
    class Tensor:
        def __init__(self, values):
            self.values = list(values)

        def float(self):
            return self

        def __len__(self):
            return len(self.values)

        def __getitem__(self, item):
            return Tensor(self.values[item])

    torch = ModuleType("torch")
    torch.from_numpy = lambda values: Tensor(values)
    torch.nn = SimpleNamespace(
        functional=SimpleNamespace(
            pad=lambda chunk, padding: Tensor(chunk.values + [0.0] * padding[1])
        )
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    silero = ModuleType("silero_vad")
    model = SimpleNamespace(
        reset_states=lambda: None,
        __call__=lambda chunk, sample_rate: SimpleNamespace(item=lambda: 0.75),
    )

    class CallableModel:
        def reset_states(self):
            pass

        def __call__(self, chunk, sample_rate):
            return SimpleNamespace(item=lambda: 0.75)

    silero.load_silero_vad = lambda onnx: CallableModel()
    monkeypatch.setitem(sys.modules, "silero_vad", silero)
    values, extractor = prosody._speech_probabilities(
        np.ones(700, dtype=np.float32), 16000, 5, prefer_neural=True
    )
    assert extractor == "silero-vad-6.2-onnx"
    assert values.tolist() == pytest.approx([0.75] * 5)
    fallback, fallback_name = prosody._speech_probabilities(
        np.ones(10), 16000, 1, prefer_neural=False
    )
    assert fallback.size == 0
    assert fallback_name == "energy-fallback"
    assert model is not None


@pytest.mark.parametrize(
    "intensity,rate,voiced,expected",
    [
        (0.9, 2.0, 1.0, "shouting"),
        (0.8, 5.0, 1.0, "urgent"),
        (0.7, 2.0, 1.0, "angry"),
        (0.2, 2.0, 0.4, "whispered"),
        (0.3, 2.0, 1.0, "restrained"),
        (0.5, 5.0, 1.0, "tense"),
        (0.5, 2.0, 1.0, "neutral"),
    ],
)
def test_delivery_label_boundaries(intensity, rate, voiced, expected) -> None:
    assert prosody._delivery_label(intensity, rate, voiced) == expected


def test_performance_instruction_variants() -> None:
    quiet = _profile(
        intensity=0.2,
        speech_rate=2.0,
        pauses=[Pause(start_ms=100, duration_ms=150)],
        emphasis=[Emphasis(word_index=0, strength=0.8, source_concept="urgency")],
        terminal_contour="falling",
    )
    instruction = prosody.build_performance_instruction(quiet, "Wait.")
    assert "Begin quietly" in instruction
    assert "measured pace" in instruction
    assert "150 ms" in instruction
    assert "urgency" in instruction

    strong = _profile(intensity=0.9, speech_rate=5.0)
    instruction = prosody.build_performance_instruction(strong, "Go.", ["Go"])
    assert "strong intensity" in instruction
    assert "brisk pace" in instruction
    assert "Go" in instruction


def test_silent_audio_is_rejected(audio_factory) -> None:
    silent = audio_factory("silent.wav", amplitude=0.0)
    with pytest.raises(ValueError, match="silent audio"):
        prosody.analyze_performance(silent, Transcript(text="silence", language="en"))
