from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from dubcore.models import MediaAsset, MediaProbe, new_id
from dubcore.storage import atomic_write_json, read_json, safe_component


class MediaError(RuntimeError):
    pass


def _run(command: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as exc:
        stderr = getattr(exc, "stderr", None)
        detail = str(stderr or exc).strip()
        raise MediaError(detail) from exc


def probe_media(path: Path, ffprobe: str = "ffprobe", timeout: int = 30) -> MediaProbe:
    result = _run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        timeout,
    )
    payload = json.loads(result.stdout)
    audio_streams = [
        stream for stream in payload.get("streams", []) if stream.get("codec_type") == "audio"
    ]
    if not audio_streams:
        raise MediaError("source has no audio stream")
    audio = audio_streams[0]
    video = next(
        (stream for stream in payload.get("streams", []) if stream.get("codec_type") == "video"),
        None,
    )
    duration_seconds = float(
        audio.get("duration") or payload.get("format", {}).get("duration") or 0
    )
    if duration_seconds <= 0:
        raise MediaError("source duration is unavailable")
    return MediaProbe(
        duration_ms=round(duration_seconds * 1000),
        audio_stream_index=int(audio["index"]),
        sample_rate=int(audio["sample_rate"]),
        channels=int(audio["channels"]),
        channel_layout=audio.get("channel_layout"),
        video_frame_rate=video.get("avg_frame_rate") if video else None,
        format_name=str(payload.get("format", {}).get("format_name", "unknown")),
    )


def extract_audio(
    source: Path,
    destination: Path,
    *,
    sample_rate: int,
    channels: int,
    ffmpeg: str = "ffmpeg",
    stream_index: int = 0,
    channel_index: int | None = None,
    channel_name: str | None = None,
    start_ms: int | None = None,
    end_ms: int | None = None,
    timeout: int = 300,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if start_ms is not None:
        command += ["-ss", f"{start_ms / 1000:.3f}"]
    command += ["-i", str(source)]
    if end_ms is not None and start_ms is not None:
        command += ["-t", f"{(end_ms - start_ms) / 1000:.3f}"]
    command += ["-map", f"0:{stream_index}"]
    if channel_index is not None and channel_name is not None:
        raise ValueError("select a channel by index or name, not both")
    if channel_index is not None or channel_name is not None:
        source_channel = f"c{channel_index}" if channel_index is not None else channel_name
        command += ["-af", f"pan=mono|c0={source_channel}"]
        channels = 1
    command += [
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-c:a",
        "pcm_f32le",
        str(destination),
    ]
    _run(command, timeout)


def _extract_ingest_derivatives(
    source: Path,
    master: Path,
    channel_outputs: list[Path],
    *,
    stream_index: int,
    channels: int,
    analysis: Path | None,
    analysis_channel_name: str | None,
    ffmpeg: str,
    timeout: int = 300,
) -> None:
    destinations = [master, *channel_outputs]
    if analysis is not None:
        destinations.append(analysis)
    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source)]

    def add_output(
        destination: Path,
        *,
        sample_rate: int,
        output_channels: int,
        audio_filter: str | None = None,
    ) -> None:
        command.extend(["-map", f"0:{stream_index}"])
        if audio_filter is not None:
            command.extend(["-af", audio_filter])
        command.extend(
            [
                "-ar",
                str(sample_rate),
                "-ac",
                str(output_channels),
                "-c:a",
                "pcm_f32le",
                str(destination),
            ]
        )

    add_output(master, sample_rate=48000, output_channels=channels)
    for index, destination in enumerate(channel_outputs):
        add_output(
            destination,
            sample_rate=48000,
            output_channels=1,
            audio_filter=f"pan=mono|c0=c{index}",
        )
    if analysis is not None:
        add_output(
            analysis,
            sample_rate=16000,
            output_channels=1,
            audio_filter=(
                f"pan=mono|c0={analysis_channel_name}"
                if analysis_channel_name is not None
                else None
            ),
        )
    _run(command, timeout)


def ingest_media(
    source: Path,
    project_dir: Path,
    project_id: str,
    *,
    dialogue_source: str = "downmix",
    manual_dialogue_path: Path | None = None,
    media_id: str | None = None,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
) -> MediaAsset:
    if not source.is_file():
        raise FileNotFoundError(source)
    probe = probe_media(source, ffprobe)
    media_id = media_id or new_id("media")
    media_root = project_dir / "media"
    media_root.mkdir(parents=True, exist_ok=True)
    final_dir = media_root / media_id
    metadata_path = final_dir / "metadata.json"
    if metadata_path.is_file():
        existing = MediaAsset.model_validate(read_json(metadata_path))
        if existing.id == media_id and existing.project_id == project_id:
            return existing
        raise MediaError(f"media id already belongs to a different asset: {media_id}")
    if final_dir.exists():
        recovery = media_root / f".{media_id}.incomplete-{new_id('recovery')}"
        final_dir.replace(recovery)
    staging = Path(tempfile.mkdtemp(prefix=f".{media_id}-", dir=media_root))
    try:
        staged_original = staging / f"original_{safe_component(source.name)}"
        shutil.copy2(source, staged_original)
        staged_master = staging / "master_48k_f32.wav"
        staged_analysis = staging / "analysis_16k_mono.wav"

        staged_channels = (
            [staging / f"channel_{channel + 1:02d}.wav" for channel in range(probe.channels)]
            if probe.channels > 1
            else []
        )

        staged_dialogue_source: Path | None = None
        if dialogue_source in {"stem", "manual"}:
            if manual_dialogue_path is None or not manual_dialogue_path.is_file():
                raise MediaError("a valid dialogue stem is required")
            staged_dialogue_source = (
                staging / f"dialogue_source_{safe_component(manual_dialogue_path.name)}"
            )
            shutil.copy2(manual_dialogue_path, staged_dialogue_source)
            dialogue_input = staged_dialogue_source
            dialogue_probe = probe_media(staged_dialogue_source, ffprobe)
            if abs(dialogue_probe.duration_ms - probe.duration_ms) > 250:
                raise MediaError(
                    "dialogue stem duration must match the source media time base within 250 ms"
                )
            dialogue_stream_index = dialogue_probe.audio_stream_index
            dialogue_channel = None
        else:
            no_center_layouts = {
                "stereo",
                "2.1",
                "quad",
                "quad(side)",
                "hexagonal",
                "octagonal",
            }
            if dialogue_source == "center" and (
                probe.channels < 3
                or probe.channel_layout is None
                or probe.channel_layout in no_center_layouts
            ):
                raise MediaError(
                    "center-channel dialogue requires an explicit channel layout containing FC"
                )
            dialogue_input = staged_original
            dialogue_stream_index = probe.audio_stream_index
            dialogue_channel = None
        combined_analysis = dialogue_input == staged_original
        _extract_ingest_derivatives(
            staged_original,
            staged_master,
            staged_channels,
            stream_index=probe.audio_stream_index,
            channels=probe.channels,
            analysis=staged_analysis if combined_analysis else None,
            analysis_channel_name="FC" if dialogue_source == "center" else None,
            ffmpeg=ffmpeg,
        )
        if not combined_analysis:
            extract_audio(
                dialogue_input,
                staged_analysis,
                sample_rate=16000,
                channels=1,
                ffmpeg=ffmpeg,
                stream_index=dialogue_stream_index,
                channel_index=dialogue_channel,
            )
        media = MediaAsset(
            id=media_id,
            project_id=project_id,
            original_path=final_dir / staged_original.name,
            master_audio_path=final_dir / staged_master.name,
            analysis_audio_path=final_dir / staged_analysis.name,
            channel_paths=[final_dir / path.name for path in staged_channels],
            dialogue_source_path=final_dir / staged_dialogue_source.name
            if staged_dialogue_source
            else None,
            dialogue_source=dialogue_source,
            probe=probe,
        )
        atomic_write_json(staging / "metadata.json", media.model_dump(mode="json"))
        staging.replace(final_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return media


def extract_segment(
    media: Path,
    destination: Path,
    start_ms: int,
    end_ms: int,
    *,
    sample_rate: int = 16000,
    ffmpeg: str = "ffmpeg",
) -> None:
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError("invalid segment window")
    extract_audio(
        media,
        destination,
        sample_rate=sample_rate,
        channels=1,
        ffmpeg=ffmpeg,
        start_ms=start_ms,
        end_ms=end_ms,
    )
