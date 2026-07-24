from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from dubcore.audio import EPSILON, read_audio_mono
from dubcore.models import Emphasis, Pause, PerformanceProfile, Transcript


def _frames(audio: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    if len(audio) < frame_length:
        audio = np.pad(audio, (0, frame_length - len(audio)))
    frame_count = 1 + math.ceil((len(audio) - frame_length) / hop_length)
    padded_length = (frame_count - 1) * hop_length + frame_length
    padded = np.pad(audio, (0, max(0, padded_length - len(audio))))
    return np.lib.stride_tricks.sliding_window_view(padded, frame_length)[::hop_length].copy()


def _autocorrelation_f0(frames: np.ndarray, sample_rate: int) -> np.ndarray:
    min_lag = max(1, sample_rate // 500)
    max_lag = min(frames.shape[1] - 1, sample_rate // 65)
    values = np.full(len(frames), np.nan, dtype=np.float64)
    window = np.hanning(frames.shape[1])
    for index, frame in enumerate(frames):
        centered = (frame - np.mean(frame)) * window
        energy = float(np.dot(centered, centered))
        if energy < 1e-7:
            continue
        corr = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
        search = corr[min_lag : max_lag + 1]
        if search.size == 0:
            continue
        lag = min_lag + int(np.argmax(search))
        if corr[lag] / (corr[0] + EPSILON) >= 0.3:
            values[index] = sample_rate / lag
    return values


def _pitch(
    audio: np.ndarray,
    sample_rate: int,
    frame_length: int,
    hop_length: int,
    *,
    prefer_neural: bool,
) -> tuple[np.ndarray, np.ndarray, str]:
    if prefer_neural:
        try:
            import torch
            import torchcrepe

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            waveform = torch.from_numpy(audio).float().unsqueeze(0).to(device)
            with torch.inference_mode():
                pitch, periodicity = torchcrepe.predict(
                    waveform,
                    sample_rate,
                    hop_length,
                    65,
                    500,
                    model="full",
                    batch_size=1024,
                    device=device,
                    return_periodicity=True,
                    pad=False,
                )
                periodicity = torchcrepe.filter.median(periodicity, 3)
            return (
                pitch.squeeze(0).detach().cpu().numpy().astype(np.float64),
                periodicity.squeeze(0).detach().cpu().numpy().astype(np.float64),
                f"torchcrepe-full:{device}",
            )
        except (ImportError, RuntimeError, TypeError, ValueError):
            pass
        try:
            import librosa

            f0, _, voiced_probability = librosa.pyin(
                audio,
                fmin=65,
                fmax=500,
                sr=sample_rate,
                frame_length=frame_length,
                hop_length=hop_length,
                center=False,
            )
            return (
                np.asarray(f0, dtype=np.float64),
                np.asarray(voiced_probability, dtype=np.float64),
                "librosa.pyin",
            )
        except (ImportError, ValueError):
            pass
    f0 = _autocorrelation_f0(_frames(audio, frame_length, hop_length), sample_rate)
    return f0, np.where(np.isfinite(f0), 0.5, 0.0), "autocorrelation"


def _speech_probabilities(
    audio: np.ndarray, sample_rate: int, frame_count: int, *, prefer_neural: bool
) -> tuple[np.ndarray, str]:
    if not prefer_neural:
        return np.array([], dtype=np.float64), "energy-fallback"
    try:
        import torch
        from silero_vad import load_silero_vad

        model = load_silero_vad(onnx=True)
        model.reset_states()
        window = 512 if sample_rate == 16000 else 256
        probabilities: list[float] = []
        waveform = torch.from_numpy(audio).float()
        for start in range(0, len(waveform), window):
            chunk = waveform[start : start + window]
            if len(chunk) < window:
                chunk = torch.nn.functional.pad(chunk, (0, window - len(chunk)))
            probabilities.append(float(model(chunk, sample_rate).item()))
        if not probabilities:
            raise ValueError("Silero returned no speech probabilities")
        values = np.interp(
            np.linspace(0, len(probabilities) - 1, frame_count),
            np.arange(len(probabilities)),
            probabilities,
        )
        return values, "silero-vad-6.2-onnx"
    except (ImportError, RuntimeError, TypeError, ValueError, AttributeError):
        return np.array([], dtype=np.float64), "energy-fallback"


def _detect_pauses(
    energy_db: np.ndarray, voiced: np.ndarray, hop_ms: int, transcript: Transcript
) -> list[Pause]:
    quiet = (energy_db < max(-45, float(np.median(energy_db) - 16))) & ~voiced
    padded = np.pad(quiet.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    pauses: list[Pause] = []
    for start, end in zip(starts, ends, strict=True):
        duration = int((end - start) * hop_ms)
        if duration < 90:
            continue
        start_ms = int(start * hop_ms)
        after_word = None
        for index, word in enumerate(transcript.words):
            if word.end_ms <= start_ms:
                after_word = index
            else:
                break
        pauses.append(Pause(start_ms=start_ms, duration_ms=duration, after_word_index=after_word))
    for index, (left, right) in enumerate(
        zip(transcript.words, transcript.words[1:], strict=False)
    ):
        gap = right.start_ms - left.end_ms
        if gap < 90:
            continue
        candidate = Pause(start_ms=left.end_ms, duration_ms=gap, after_word_index=index)
        overlapping = next(
            (
                pause
                for pause in pauses
                if pause.start_ms < candidate.start_ms + candidate.duration_ms
                and candidate.start_ms < pause.start_ms + pause.duration_ms
            ),
            None,
        )
        if overlapping is None:
            pauses.append(candidate)
        else:
            combined_start = min(overlapping.start_ms, candidate.start_ms)
            combined_end = max(
                overlapping.start_ms + overlapping.duration_ms,
                candidate.start_ms + candidate.duration_ms,
            )
            pauses[pauses.index(overlapping)] = Pause(
                start_ms=combined_start,
                duration_ms=combined_end - combined_start,
                after_word_index=index,
            )
    return sorted(pauses, key=lambda pause: pause.start_ms)


def _detect_emphasis(
    relative_energy: np.ndarray,
    relative_pitch: np.ndarray,
    hop_ms: int,
    transcript: Transcript,
    pauses: list[Pause],
) -> list[Emphasis]:
    if not transcript.words:
        return []
    pitch_motion = np.abs(np.diff(np.nan_to_num(relative_pitch), prepend=0))
    salience = np.maximum(relative_energy, 0) / 12 + np.minimum(pitch_motion / 8, 1)
    peak_indices, _ = find_peaks(salience, distance=max(1, 80 // hop_ms), prominence=0.2)
    emphasis: list[Emphasis] = []
    for word_index, word in enumerate(transcript.words):
        start = max(0, word.start_ms // hop_ms)
        end = min(len(salience), max(start + 1, math.ceil(word.end_ms / hop_ms)))
        word_peak = float(np.max(salience[start:end])) if end > start else 0
        has_peak = any(start <= peak < end for peak in peak_indices)
        adjacent_pause = any(
            abs(pause.start_ms - word.end_ms) < 120
            or abs(pause.start_ms + pause.duration_ms - word.start_ms) < 120
            for pause in pauses
        )
        strength = min(1.0, word_peak / 1.5 + (0.15 if adjacent_pause else 0))
        if (has_peak and strength >= 0.45) or adjacent_pause:
            emphasis.append(
                Emphasis(word_index=word_index, strength=strength, source_concept=word.text)
            )
    return sorted(emphasis, key=lambda value: value.strength, reverse=True)[:4]


def _delivery_label(intensity: float, speech_rate: float, voiced_ratio: float) -> str:
    if intensity > 0.86:
        return "shouting"
    if intensity > 0.7 and speech_rate > 4.5:
        return "urgent"
    if intensity > 0.68:
        return "angry"
    if intensity < 0.25 and voiced_ratio < 0.55:
        return "whispered"
    if intensity < 0.38:
        return "restrained"
    if speech_rate > 4.5:
        return "tense"
    return "neutral"


def _speech_units(text: str, language: str, word_count: int) -> tuple[int, str, float]:
    if language == "ko":
        units = len(re.findall(r"[\uac00-\ud7af]", text)) + len(re.findall(r"[A-Za-z0-9]+", text))
        return units, "hangul_syllables_per_second", 2.3
    if language == "ja":
        units = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff]", text)) + len(
            re.findall(r"[A-Za-z0-9]+", text)
        )
        return units, "japanese_morae_per_second", 2.0
    return word_count, "words_per_second", 1.0


def analyze_performance(
    path: Path,
    transcript: Transcript,
    *,
    prefer_neural: bool = True,
) -> PerformanceProfile:
    audio, sample_rate = read_audio_mono(path, target_sample_rate=16000)
    if not np.any(np.abs(audio) > EPSILON):
        raise ValueError("cannot analyze silent audio")
    frame_length = round(sample_rate * 0.04)
    hop_length = round(sample_rate * 0.01)
    hop_ms = round(hop_length / sample_rate * 1000)
    framed = _frames(audio, frame_length, hop_length)
    rms = np.sqrt(np.mean(framed * framed, axis=1) + EPSILON)
    energy_db = 20 * np.log10(rms + EPSILON)
    relative_energy = energy_db - np.median(energy_db)
    f0, periodicity, pitch_extractor = _pitch(
        audio,
        sample_rate,
        frame_length,
        hop_length,
        prefer_neural=prefer_neural,
    )
    common = min(len(f0), len(periodicity), len(relative_energy))
    f0 = f0[:common]
    periodicity = periodicity[:common]
    relative_energy = relative_energy[:common]
    energy_db = energy_db[:common]
    voiced = np.isfinite(f0) & (periodicity >= 0.21)
    f0 = np.where(voiced, f0, np.nan)
    speech_confidence, speech_extractor = _speech_probabilities(
        audio,
        sample_rate,
        len(relative_energy),
        prefer_neural=prefer_neural,
    )
    if not speech_confidence.size:
        threshold = max(-45, float(np.median(energy_db) - 16))
        speech_confidence = 1 / (1 + np.exp(-(energy_db - threshold) / 3))
    median_f0 = float(np.nanmedian(f0)) if np.any(voiced) else 1.0
    relative_f0 = np.where(voiced, 12 * np.log2(f0 / median_f0), np.nan)
    pauses = _detect_pauses(energy_db, voiced, hop_ms, transcript)
    emphasis = _detect_emphasis(relative_energy, relative_f0, hop_ms, transcript, pauses)

    voiced_ratio = float(np.mean(voiced))
    duration_seconds = max(len(audio) / sample_rate, EPSILON)
    voiced_seconds = max(voiced_ratio * duration_seconds, EPSILON)
    unit_count, speech_rate_unit, label_rate_scale = _speech_units(
        transcript.text, transcript.language, len(transcript.words)
    )
    speech_rate = unit_count / voiced_seconds if unit_count else 0.0
    normalized_label_rate = speech_rate / label_rate_scale
    p95 = float(np.percentile(np.abs(audio), 95))
    intensity = float(np.clip((20 * np.log10(p95 + EPSILON) + 45) / 35, 0, 1))
    terminal = relative_f0[np.isfinite(relative_f0)]
    if len(terminal) >= 6:
        tail = terminal[-max(6, len(terminal) // 5) :]
        slope = float(np.polyfit(np.arange(len(tail)), tail, 1)[0] * len(tail))
    else:
        slope = 0.0
    contour = "rising" if slope > 1.5 else "falling" if slope < -1.5 else "level"
    return PerformanceProfile(
        duration_ms=round(duration_seconds * 1000),
        frame_hop_ms=hop_ms,
        relative_f0_st=[
            None if not np.isfinite(value) else round(float(value), 3) for value in relative_f0
        ],
        relative_energy_db=[round(float(value), 3) for value in relative_energy],
        f0_confidence=[round(float(value), 4) for value in periodicity],
        speech_mask_confidence=[round(float(value), 4) for value in speech_confidence],
        pauses=pauses,
        emphasis=emphasis,
        voiced_ratio=voiced_ratio,
        voiced_duration_ms=round(voiced_seconds * 1000),
        speech_rate=speech_rate,
        speech_rate_unit=speech_rate_unit,
        intensity=intensity,
        terminal_contour=contour,
        delivery_label=_delivery_label(intensity, normalized_label_rate, voiced_ratio),
        extractor_provenance={
            "pitch": pitch_extractor,
            "speech_mask": speech_extractor,
            "energy": "rms-40ms",
        },
    )


def build_performance_instruction(
    profile: PerformanceProfile,
    target_text: str,
    target_emphasis_words: list[str] | None = None,
) -> str:
    clauses = [f"Speak with a {profile.delivery_label} delivery."]
    if profile.intensity < 0.45:
        clauses.append("Begin quietly and deliberately.")
    elif profile.intensity > 0.75:
        clauses.append("Use strong intensity without clipping or strain.")
    if profile.speech_rate > 4.5:
        clauses.append("Keep a brisk pace.")
    elif profile.speech_rate and profile.speech_rate < 2.5:
        clauses.append("Use a measured pace.")
    for pause in profile.pauses[:2]:
        clauses.append(
            f"Preserve a pause of about {pause.duration_ms} ms near the corresponding clause boundary."
        )
    if target_emphasis_words:
        words = ", ".join(target_emphasis_words[:3])
        clauses.append(f"Sharply emphasize these target-language words: {words}.")
    elif profile.emphasis:
        concepts = ", ".join(item.source_concept for item in profile.emphasis[:3])
        clauses.append(f"Emphasize the target-language words carrying these concepts: {concepts}.")
    clauses.append(f"Finish with a {profile.terminal_contour} pitch contour.")
    clauses.append(f"Deliver exactly this text and do not continue: {target_text}")
    return " ".join(clauses)
