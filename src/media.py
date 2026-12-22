"""Helpers to join generated clips into a single video with ffmpeg."""

import shutil
import subprocess
import tempfile
from pathlib import Path


def ffmpeg_path() -> str:
    """Absolute path to the ffmpeg binary (bundled with imageio-ffmpeg)."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on the environment
        found = shutil.which("ffmpeg")
        if found:
            return found
        raise SystemExit(
            "ffmpeg is not available. Install `imageio-ffmpeg` (see requirements.txt) or "
            "ffmpeg on the system."
        ) from exc


def concat_videos(clips: list[str | Path], output_path: str | Path, audio: str | Path | None = None) -> Path:
    """Concatenate `clips` in order into a single mp4, optionally muxing an audio track.

    The clips are re-encoded from their own paths without any filter graph, so they only
    need to share the same resolution and pixel format (Wan2.2 already produces that).
    """
    if not clips:
        raise SystemExit("There are no clips to concatenate")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    missing = [str(c) for c in clips if not Path(c).exists()]
    if missing:
        raise SystemExit("Missing clip(s): " + ", ".join(missing))

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as list_file:
        for clip in clips:
            list_file.write(f"file '{Path(clip).resolve()}'\n")
        list_name = list_file.name

    command = [
        ffmpeg_path(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        list_name,
    ]
    if audio is not None:
        if not Path(audio).exists():
            raise SystemExit(f"Missing audio file: {audio}")
        command += ["-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-shortest"]
    else:
        command += ["-an"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path)]

    subprocess.run(command, check=True)
    Path(list_name).unlink(missing_ok=True)
    return output_path