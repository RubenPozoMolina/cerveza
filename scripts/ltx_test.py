"""Render shots of the screenplay with LTX-2, to compare it with the Wan2.2 clips.

It reuses the start and end frames that `scripts/generate_video.py` already created in
`output/clips/` (`scene<id>_shot<id>_start.png` and `..._end.png`), so the only thing that changes
with respect to the Wan2.2 clip is the video model. Every execution saves its clips in a new
numbered folder, `output/ltx/run_0001/`, `run_0002/`, ...: the folder with the highest number holds
the latest output. Earlier runs and the Wan2.2 clips are never touched.

LTX-2 is driven by a flowing description of what happens, in the present tense. The distilled
checkpoint has no negative prompt, so the `negative` section of the style guide is left out and
the prompt describes what you want. The style, color palette and lighting come from
`input/style.md`, like in the rest of the project.

Examples:

    # shot 1.1 (the default), at full quality
    python scripts/ltx_test.py

    # a shot with a character
    python scripts/ltx_test.py --shots 1.5

    # quick run: half resolution, no refinement stage
    python scripts/ltx_test.py --no-upscale
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageChops, ImageStat  # noqa: E402

from scripts.common import STYLE_GUIDE, load_screenplay, next_run_dir  # noqa: E402
from scripts.generate_video import ambient_motion, character_block, select_shots  # noqa: E402
from src.ltx_video_generator import LtxVideoGenerator  # noqa: E402

DEFAULT_SHOTS = ["1.1"]
# LTX-2 is trained at 24 fps and needs a number of frames of the form 8k + 1.
FPS = 24


def frames_for_duration(duration_seconds: float, fps: int) -> int:
    """Smallest number of frames of the form 8k + 1 that covers the shot duration."""
    target = max(9, round(duration_seconds * fps))
    return -(-(target - 1) // 8) * 8 + 1


def ltx_prompt(scene: dict, shot: dict, with_style: bool = True) -> str:
    """Prompt for LTX-2: the look, the place, the shot and the motion, as a single paragraph.

    The start and end frames already carry the look of the film, so `with_style=False` leaves the
    style guide out and the prompt only describes the place and the motion.
    """
    location = scene["location"]
    parts = []
    if with_style:
        parts.append(STYLE_GUIDE.fragment("base style", "color palette", "lighting").strip())
    parts += [
        f"The setting is the {location['name']}. {location['description']}",
        shot["description"],
    ]
    if shot.get("camera"):
        parts.append(f"Camera: {shot['camera']}.")
    if shot.get("characters"):
        parts.append(character_block(scene, shot).strip())
        if shot.get("action"):
            parts.append(f"Action of the character: {shot['action']}")
        if shot.get("end_pose"):
            parts.append(
                "During the shot the character moves smoothly and naturally, with weight and "
                f"momentum, from the starting pose to this final pose: {shot['end_pose']}"
            )
        if shot.get("emotion"):
            parts.append(f"Facial expression: {shot['emotion']}.")
    parts.append(f"Ambient motion: {ambient_motion(scene)}.")
    return " ".join(" ".join(parts).split())


def frame_difference(frame: Image.Image, reference: Image.Image) -> float:
    """Mean absolute difference (0-255) between a video frame and an image resized to match."""
    reference = reference.convert("RGB").resize(frame.size, Image.LANCZOS)
    difference = ImageChops.difference(frame.convert("RGB"), reference)
    return sum(ImageStat.Stat(difference).mean) / 3


def main():
    parser = argparse.ArgumentParser(
        description="Render shots of the screenplay with LTX-2 to compare them with Wan2.2."
    )
    parser.add_argument("--screenplay", default=str(ROOT / "input" / "screenplay.json"))
    parser.add_argument("--shots", nargs="*", default=DEFAULT_SHOTS, help="shots to render, e.g. 1.1 1.5")
    parser.add_argument(
        "--frames-dir",
        default=str(ROOT / "output" / "clips"),
        help="folder with the start and end frames created by scripts/generate_video.py",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "output" / "ltx"),
        help="folder where the numbered run folders (run_0001, run_0002, ...) are created",
    )
    parser.add_argument("--frames", type=int, default=0, help="override the frames per shot (8k + 1)")
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-area",
        type=int,
        default=512 * 640,
        help="pixels of the first stage; the final video is 2x wider and 2x higher",
    )
    parser.add_argument("--no-upscale", action="store_true", help="skip the 2x upsampler and refinement stage")
    parser.add_argument(
        "--no-stage-2-conditions",
        action="store_true",
        help="do not apply the first and last frame again in the refinement stage",
    )
    parser.add_argument(
        "--no-style",
        action="store_true",
        help="leave the style guide out of the prompt (the frames already carry the look)",
    )
    args = parser.parse_args()

    screenplay = load_screenplay(args.screenplay)
    shots = select_shots(screenplay["scenes"], args.shots)
    if not shots:
        raise SystemExit("No shot selected")

    frames_dir = Path(args.frames_dir)

    jobs = []
    for scene, shot in shots:
        label = f"scene{scene['id']}_shot{shot['id']}"
        start_frame = frames_dir / f"{label}_start.png"
        end_frame = frames_dir / f"{label}_end.png"
        missing = [str(p) for p in (start_frame, end_frame) if not p.exists()]
        if missing:
            raise SystemExit(
                f"Missing frame(s): {', '.join(missing)}. Create them with "
                f"`python scripts/generate_video.py --shots {scene['id']}.{shot['id']} --images-only`."
            )
        jobs.append((scene, shot, label, start_frame, end_frame))

    # Created only after the frames are checked, so a wrong command leaves no empty run behind.
    run_dir = next_run_dir(args.output_dir)
    print(f"Run folder: {run_dir}")

    generator = LtxVideoGenerator()
    for scene, shot, label, start_frame, end_frame in jobs:
        clip = run_dir / f"{label}.mp4"
        prompt = ltx_prompt(scene, shot, with_style=not args.no_style)
        num_frames = args.frames or frames_for_duration(shot["duration_seconds"], args.fps)
        print(f"\n=== Clip {label} ({num_frames} frames at {args.fps} fps)")
        print(f"Prompt: {prompt}")
        started = time.time()
        frames = generator.generate(
            first_image=start_frame,
            last_image=end_frame,
            prompt=prompt,
            output_path=clip,
            num_frames=num_frames,
            fps=args.fps,
            seed=args.seed,
            max_area=args.max_area,
            upscale=not args.no_upscale,
            condition_stage_2=not args.no_stage_2_conditions,
        )
        print(f"Clip saved to {clip}: {len(frames)} frames of {frames[0].size[0]}x{frames[0].size[1]} px "
              f"in {time.time() - started:.0f} s")
        print(
            "Mean difference (0-255) between the video and the given images: "
            f"first frame {frame_difference(frames[0], Image.open(start_frame)):.2f}, "
            f"last frame {frame_difference(frames[-1], Image.open(end_frame)):.2f}"
        )


if __name__ == "__main__":
    main()
