from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def audio_factory(tmp_path: Path) -> Callable[..., Path]:
    def create(
        name: str,
        *,
        duration_seconds: float = 2.0,
        sample_rate: int = 16000,
        frequency: float = 180.0,
        channels: int = 1,
        pause: tuple[float, float] | None = (0.75, 0.95),
        amplitude: float = 0.18,
    ) -> Path:
        count = round(duration_seconds * sample_rate)
        time = np.arange(count, dtype=np.float64) / sample_rate
        contour = frequency * (1 + 0.08 * np.sin(2 * np.pi * time / duration_seconds))
        phase = 2 * np.pi * np.cumsum(contour) / sample_rate
        envelope = np.minimum(1, time * 25) * np.minimum(1, (duration_seconds - time) * 25)
        audio = amplitude * (np.sin(phase) + 0.25 * np.sin(2 * phase)) * np.clip(envelope, 0, 1)
        if pause:
            start = round(pause[0] * sample_rate)
            end = round(pause[1] * sample_rate)
            audio[start:end] = 0
        if channels > 1:
            audio = np.column_stack([audio * (1 - index * 0.04) for index in range(channels)])
        path = tmp_path / name
        sf.write(path, audio.astype(np.float32), sample_rate, subtype="FLOAT")
        return path

    return create
