from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import dubcore.media as media_module
import dubcore.mixing as mixing_module
from dubcore.media import (
    MediaError,
    _extract_ingest_derivatives,
    extract_audio,
    extract_segment,
    probe_media,
)
from dubcore.mixing import (
    DialoguePlacement,
    _dialogue_level,
    _dialogue_pan,
    _render_buses,
    measure_loudness,
    mix_dialogue,
    mux_audio,
)


def _completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)


def test_media_run_wraps_process_and_executable_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for error in (
        subprocess.CalledProcessError(1, ["ffprobe"], stderr="bad media"),
        subprocess.TimeoutExpired(["ffprobe"], 1, stderr="timeout"),
        FileNotFoundError("ffprobe"),
    ):

        def fail_run(*_args, _error=error, **_kwargs):
            raise _error

        monkeypatch.setattr(media_module.subprocess, "run", fail_run)
        with pytest.raises(MediaError):
            media_module._run(["ffprobe"], 1)


def test_probe_media_validates_streams_and_duration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    responses = iter(
        [
            {"streams": [], "format": {}},
            {
                "streams": [
                    {
                        "codec_type": "audio",
                        "index": 1,
                        "sample_rate": "48000",
                        "channels": 2,
                    }
                ],
                "format": {},
            },
            {
                "streams": [
                    {
                        "codec_type": "video",
                        "avg_frame_rate": "24/1",
                    },
                    {
                        "codec_type": "audio",
                        "index": 2,
                        "sample_rate": "48000",
                        "channels": 6,
                        "channel_layout": "5.1",
                    },
                ],
                "format": {"duration": "2.5", "format_name": "matroska"},
            },
        ]
    )
    monkeypatch.setattr(
        media_module,
        "_run",
        lambda *_args: _completed(stdout=json.dumps(next(responses))),
    )

    with pytest.raises(MediaError, match="no audio"):
        probe_media(tmp_path / "none.mkv")
    with pytest.raises(MediaError, match="duration"):
        probe_media(tmp_path / "zero.mkv")
    probe = probe_media(tmp_path / "valid.mkv")
    assert probe.duration_ms == 2500
    assert probe.video_frame_rate == "24/1"
    assert probe.channel_layout == "5.1"


def test_extract_audio_builds_channel_and_window_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(
        media_module,
        "_run",
        lambda command, _timeout: commands.append(command) or _completed(),
    )
    source = tmp_path / "source.wav"
    destination = tmp_path / "nested" / "output.wav"

    extract_audio(
        source,
        destination,
        sample_rate=16000,
        channels=2,
        stream_index=3,
        channel_name="FC",
        start_ms=500,
        end_ms=1500,
    )

    command = commands[0]
    assert command[6:8] == ["-ss", "0.500"]
    assert "-t" in command and "1.000" in command
    assert "pan=mono|c0=FC" in command
    assert command[command.index("-ac") + 1] == "1"
    with pytest.raises(ValueError, match="index or name"):
        extract_audio(
            source,
            destination,
            sample_rate=16000,
            channels=1,
            channel_index=0,
            channel_name="FC",
        )


def test_extract_ingest_derivatives_uses_one_process_for_all_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    commands: list[tuple[list[str], int]] = []
    monkeypatch.setattr(
        media_module,
        "_run",
        lambda command, timeout: commands.append((command, timeout)) or _completed(),
    )
    source = tmp_path / "source.wav"
    master = tmp_path / "media" / "master.wav"
    channels = [tmp_path / "media" / f"channel_{index}.wav" for index in range(2)]
    analysis = tmp_path / "media" / "analysis.wav"

    _extract_ingest_derivatives(
        source,
        master,
        channels,
        stream_index=2,
        channels=2,
        analysis=analysis,
        analysis_channel_name="FC",
        ffmpeg="custom-ffmpeg",
        timeout=45,
    )

    assert len(commands) == 1
    command, timeout = commands[0]
    assert timeout == 45
    assert command[0] == "custom-ffmpeg"
    assert command.count("-map") == 4
    assert command.count("0:2") == 4
    assert command.count("pcm_f32le") == 4
    assert "pan=mono|c0=c0" in command
    assert "pan=mono|c0=c1" in command
    assert "pan=mono|c0=FC" in command
    assert all(path.parent.is_dir() for path in [master, *channels, analysis])
    assert all(str(path) in command for path in [master, *channels, analysis])


@pytest.mark.parametrize(("start", "end"), [(-1, 100), (100, 100), (200, 100)])
def test_extract_segment_rejects_invalid_windows(tmp_path: Path, start: int, end: int) -> None:
    with pytest.raises(ValueError, match="invalid segment"):
        extract_segment(tmp_path / "source.wav", tmp_path / "output.wav", start, end)


def test_dialogue_pan_covers_mono_stereo_center_and_invalid_layout() -> None:
    assert _dialogue_pan("mono", 1) == "anull"
    assert _dialogue_pan(None, 2, -1).startswith("pan=stereo")
    centered = _dialogue_pan("5.1", 6, 0.25)
    assert "FC=0.750000" in centered
    with pytest.raises(ValueError, match="between"):
        _dialogue_pan("stereo", 2, 2)
    with pytest.raises(MediaError, match="unsupported"):
        _dialogue_pan(None, 9)


def test_mix_dialogue_requires_at_least_one_placement(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        mix_dialogue(tmp_path / "background.wav", [], tmp_path / "mix.wav")


def test_measure_loudness_parses_json_and_rejects_bad_process_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "audio.wav"
    responses = iter(
        [
            _completed(stderr="failed", returncode=1),
            _completed(stderr="no json"),
            _completed(
                stderr='prefix {"input_i": "-23.1", "input_tp": "-1.2", "input_lra": "5.0"}'
            ),
        ]
    )
    monkeypatch.setattr(
        mixing_module.subprocess,
        "run",
        lambda *_args, **_kwargs: next(responses),
    )

    with pytest.raises(MediaError, match="failed"):
        measure_loudness(path)
    with pytest.raises(MediaError, match="measurements"):
        measure_loudness(path)
    assert measure_loudness(path) == {
        "integrated_lufs": -23.1,
        "true_peak_dbtp": -1.2,
        "loudness_range_lu": 5.0,
    }


def test_dialogue_level_reuses_precomputed_loudness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    measured: list[Path] = []
    monkeypatch.setattr(
        mixing_module,
        "analyze_audio_quality",
        lambda _path: SimpleNamespace(peak_dbfs=-3.0),
    )
    monkeypatch.setattr(
        mixing_module,
        "measure_loudness",
        lambda path, **_kwargs: measured.append(path) or {"integrated_lufs": -18.0},
    )
    path = tmp_path / "dialogue.wav"

    cached = _dialogue_level(
        DialoguePlacement(
            path,
            0,
            gain_db=2.0,
            source_integrated_lufs=-20.0,
        ),
        ffmpeg="ffmpeg",
    )
    assert cached["estimated_output_integrated_lufs"] == -18.0
    assert measured == []

    uncached = _dialogue_level(DialoguePlacement(path, 0), ffmpeg="ffmpeg")
    assert uncached["source_integrated_lufs"] == -18.0
    assert measured == [path]


def test_bus_and_mux_failures_remove_partial_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    placement = DialoguePlacement(tmp_path / "dialogue.wav", 0)
    monkeypatch.setattr(
        mixing_module.subprocess,
        "run",
        lambda *_args, **_kwargs: _completed(stderr="ffmpeg failed", returncode=1),
    )
    with pytest.raises(MediaError, match="ffmpeg failed"):
        _render_buses([placement], tmp_path / "mix.wav", "stereo", 2, 1000, ffmpeg="ffmpeg")

    destination = tmp_path / "dubbed.mkv"
    with pytest.raises(MediaError, match="ffmpeg failed"):
        mux_audio(tmp_path / "source.mkv", tmp_path / "mix.wav", destination)
    assert not destination.exists()
    assert not list(tmp_path.glob(".dubbed.*.mkv"))
