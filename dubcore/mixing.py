from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from dubcore.audio import analyze_audio_quality, duration_ms
from dubcore.media import MediaError, probe_media
from dubcore.models import DeliveryProfile


@dataclass(frozen=True)
class DialoguePlacement:
    path: Path
    start_ms: int
    gain_db: float = 0.0
    pan: float = 0.0
    source_integrated_lufs: float | None = None


def _dialogue_pan(channel_layout: str | None, channels: int, position: float = 0.0) -> str:
    if not -1 <= position <= 1:
        raise ValueError("dialogue pan must be between -1 and 1")
    if channels == 1:
        return "anull"
    layout = channel_layout or {
        2: "stereo",
        3: "3.0",
        4: "quad",
        5: "5.0",
        6: "5.1",
        7: "6.1",
        8: "7.1",
    }.get(channels)
    if layout is None:
        raise MediaError(f"unsupported output channel count: {channels}")
    layouts_without_center = {"stereo", "2.1", "quad", "hexagonal", "octagonal"}
    if layout in layouts_without_center:
        angle = (position + 1) * math.pi / 4
        left = math.cos(angle)
        right = math.sin(angle)
        return f"pan={layout}|FL={left:.6f}*c0|FR={right:.6f}*c0"
    left = max(0.0, -position)
    right = max(0.0, position)
    center = 1.0 - abs(position)
    return f"pan={layout}|FL={left:.6f}*c0|FR={right:.6f}*c0|FC={center:.6f}*c0"


def measure_loudness(path: Path, *, ffmpeg: str = "ffmpeg") -> dict[str, float]:
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-i",
        str(path),
        "-af",
        "loudnorm=I=-24:TP=-1:LRA=7:print_format=json",
        "-f",
        "null",
        "-",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
    if completed.returncode != 0:
        raise MediaError(completed.stderr.strip() or "loudness measurement failed")
    start = completed.stderr.rfind("{")
    end = completed.stderr.rfind("}")
    if start < 0 or end <= start:
        raise MediaError("ffmpeg did not return loudness measurements")
    payload = json.loads(completed.stderr[start : end + 1])
    return {
        "integrated_lufs": float(payload["input_i"]),
        "true_peak_dbtp": float(payload["input_tp"]),
        "loudness_range_lu": float(payload["input_lra"]),
    }


def _dialogue_level(placement: DialoguePlacement, *, ffmpeg: str) -> dict[str, object]:
    quality = analyze_audio_quality(placement.path)
    integrated_lufs = placement.source_integrated_lufs
    if integrated_lufs is None:
        integrated_lufs = measure_loudness(placement.path, ffmpeg=ffmpeg)["integrated_lufs"]
    return {
        "path": str(placement.path),
        "source_integrated_lufs": integrated_lufs,
        "source_peak_dbfs": quality.peak_dbfs,
        "applied_gain_db": placement.gain_db,
        "estimated_output_integrated_lufs": integrated_lufs + placement.gain_db,
        "pan": placement.pan,
    }


def mix_dialogue(
    background: Path,
    placements: list[DialoguePlacement],
    destination: Path,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    duck_original: bool = False,
    best_effort_without_me: bool = False,
    delivery_profile: DeliveryProfile | None = None,
) -> dict[str, object]:
    if not placements:
        raise ValueError("at least one dialogue placement is required")
    probe = probe_media(background, ffprobe)
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(background),
    ]
    for placement in placements:
        command += ["-i", str(placement.path)]
    filters: list[str] = []
    background_label = "bg"
    if duck_original:
        expression = "+".join(
            f"between(t,{placement.start_ms / 1000:.3f},{(placement.start_ms + duration_ms(placement.path)) / 1000:.3f})"
            for placement in placements
        )
        filters.append(f"[0:a]volume='if(gt({expression},0),0.25,1)'[{background_label}]")
    else:
        filters.append(f"[0:a]anull[{background_label}]")
    mix_inputs = [f"[{background_label}]"]
    for index, placement in enumerate(placements, start=1):
        label = f"dialogue{index}"
        delay = max(0, placement.start_ms)
        pan = _dialogue_pan(probe.channel_layout, probe.channels, placement.pan)
        filters.append(
            f"[{index}:a]{pan},volume={placement.gain_db}dB,adelay={delay}:all=1[{label}]"
        )
        mix_inputs.append(f"[{label}]")
    profile = delivery_profile or DeliveryProfile(id="source_match")
    limit = 10 ** (profile.true_peak_dbtp / 20)
    mastering = ""
    if profile.integrated_lufs is not None:
        lra = profile.loudness_range_lu or 7.0
        mastering = (
            f"loudnorm=I={profile.integrated_lufs:g}:TP={profile.true_peak_dbtp:g}:LRA={lra:g},"
        )
    filters.append(
        f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:normalize=0,"
        f"{mastering}aresample=192000,alimiter=limit={limit:.8f}:level=false,"
        "aresample=48000[out]"
    )
    fd, temporary_name = tempfile.mkstemp(prefix=".mix-", suffix=".wav", dir=destination.parent)
    os.close(fd)
    command += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[out]",
        "-ar",
        "48000",
        "-c:a",
        "pcm_f32le",
        temporary_name,
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=1800, check=False
        )
        if completed.returncode != 0:
            raise MediaError(completed.stderr.strip() or "mix failed")
        os.replace(temporary_name, destination)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temporary_name)
        raise
    dialogue_levels = [_dialogue_level(placement, ffmpeg=ffmpeg) for placement in placements]
    output_loudness = measure_loudness(destination, ffmpeg=ffmpeg)
    dialogue_bus, effects_bus = _render_buses(
        placements,
        destination,
        probe.channel_layout,
        probe.channels,
        probe.duration_ms,
        ffmpeg=ffmpeg,
    )
    return {
        "background": str(background),
        "dialogue_count": len(placements),
        "channel_layout": probe.channel_layout,
        "channels": probe.channels,
        "delivery_profile": profile.model_dump(mode="json"),
        "limiter_ceiling_dbtp": profile.true_peak_dbtp,
        "measured_true_peak_dbtp": output_loudness["true_peak_dbtp"],
        "integrated_lufs": output_loudness["integrated_lufs"],
        "loudness_range_lu": output_loudness["loudness_range_lu"],
        "best_effort_without_me": best_effort_without_me,
        "dialogue_levels": dialogue_levels,
        "dry_dialogue_bus_path": str(dialogue_bus),
        "effect_bus_path": str(effects_bus),
    }


def _render_buses(
    placements: list[DialoguePlacement],
    mix_destination: Path,
    channel_layout: str | None,
    channels: int,
    duration: int,
    *,
    ffmpeg: str,
) -> tuple[Path, Path]:
    dialogue_bus = mix_destination.with_name("dialogue-bus-48k.wav")
    effects_bus = mix_destination.with_name("effects-bus-48k.wav")
    command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    for placement in placements:
        command += ["-i", str(placement.path)]
    filters: list[str] = []
    inputs: list[str] = []
    for index, placement in enumerate(placements):
        label = f"bus{index}"
        pan = _dialogue_pan(channel_layout, channels, placement.pan)
        filters.append(
            f"[{index}:a]{pan},volume={placement.gain_db}dB,"
            f"adelay={max(0, placement.start_ms)}:all=1[{label}]"
        )
        inputs.append(f"[{label}]")
    filters.append(
        f"{''.join(inputs)}amix=inputs={len(inputs)}:duration=longest:normalize=0,"
        f"apad,atrim=duration={duration / 1000:.6f},asplit=2[dry][fxbase]"
    )
    filters.append("[fxbase]volume=0[fx]")
    command += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[dry]",
        "-ar",
        "48000",
        "-c:a",
        "pcm_f32le",
        str(dialogue_bus),
        "-map",
        "[fx]",
        "-ar",
        "48000",
        "-c:a",
        "pcm_f32le",
        str(effects_bus),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    if completed.returncode != 0:
        raise MediaError(completed.stderr.strip() or "dialogue/effect bus rendering failed")
    return dialogue_bus, effects_bus


def mux_audio(
    source_media: Path,
    mixed_audio: Path,
    destination: Path,
    *,
    ffmpeg: str = "ffmpeg",
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=destination.suffix, dir=destination.parent
    )
    os.close(fd)
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_media),
        "-i",
        str(mixed_audio),
        "-map",
        "0:v?",
        "-map",
        "1:a:0",
        "-map_metadata",
        "0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "320k",
        "-shortest",
        temporary_name,
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=1800, check=False
        )
        if completed.returncode != 0:
            raise MediaError(completed.stderr.strip() or "media mux failed")
        os.replace(temporary_name, destination)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temporary_name)
        raise
