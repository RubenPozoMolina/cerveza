import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.flux_image_editor import FluxImageEditor  # noqa: E402
from src.video_generator import VideoGenerator  # noqa: E402
from scripts.common import STYLE, load_characters  # noqa: E402

# Character description shared by the start/end image prompts, taken from the
# normalized character sheet so it stays in sync with input/characters.json.
_monk = load_characters(["monk"])[0]
CHARACTER = (
    f"Keep exactly the same character as the input image: {_monk['features']} "
    "The character has no horns of any kind. "
    "Render everything in the same style: " + STYLE + " "
)

WALKING = (
    "Show him full body, captured mid-stride while walking: one foot planted on the "
    "ground and the other leg lifted forward in a clear walking pose, body leaning "
    "slightly forward in motion, robe swinging with the step. He is clearly walking, "
    "not standing still."
)

START_PROMPT = (
    CHARACTER
    + WALKING
    + " Looking ahead with a neutral, slightly curious expression. Place him at the edge "
    "of a dark enchanted forest at dusk, with thick low fog and faint green magical "
    "lights between the trees."
)

END_PROMPT = (
    "Keep the input image exactly as it is: the same character design, the same face, "
    "head, body proportions, outfit, colors, held objects, stylized 3D animated "
    "style, camera framing and lighting. Change ONLY the pose and the facial "
    "expression: he is now deep inside a dense, misty enchanted forest at night, "
    "captured mid-stride while walking, with one foot lifted forward. Give him an "
    "exaggerated cartoon expression of mild fear and unease, not terror: slightly "
    "widened eyes, raised eyebrows, a tense wobbly mouth and a wary sideways glance, "
    "as if he heard something nearby. He is nervous but not screaming. No text."
)

VIDEO_PROMPT = (
    "A stylized 3D animated feature film scene, Pixar / DreamWorks style, with smooth "
    "surfaces and soft cinematic lighting. The monk walks through a misty enchanted "
    "forest with green magical lights. He looks around nervously and gradually realizes "
    "he is lost, ending up worried and glancing sideways."
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate the start and end images from the normalized monk with FLUX.2, "
            "then generate a video between them with Wan2.2."
        )
    )
    parser.add_argument("--source", default=str(ROOT / "input" / "normalized" / "monk.png"))
    parser.add_argument("--first", default=str(ROOT / "output" / "monk_start.png"))
    parser.add_argument("--last", default=str(ROOT / "output" / "monk_end.png"))
    parser.add_argument("--output", default=str(ROOT / "output" / "monk_transition.mp4"))
    parser.add_argument("--frames", type=int, default=81, help="number of frames (81 = ~5 s)")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="regenerate the start and end images even if they already exist",
    )
    parser.add_argument(
        "--skip-end-image",
        action="store_true",
        help="reuse the existing end image instead of regenerating it "
        "(useful when only the start image changed)",
    )
    args = parser.parse_args()

    # Step 1a: create the start image from the normalized character sheet.
    if args.regenerate or not Path(args.first).exists():
        editor = FluxImageEditor()
        editor.edit(
            image=args.source,
            prompt=START_PROMPT,
            output_path=args.first,
            seed=args.seed,
        )
        editor.unload()
        print(f"Image saved to {args.first}")

    # Step 1b: create the end image FROM the start image, so the character
    # design stays identical and only the pose/expression/scenery change.
    # (--skip-end-image keeps an end image the user already approved.)
    end_missing = args.regenerate and not args.skip_end_image
    if end_missing or not Path(args.last).exists():
        source_for_end = args.first if Path(args.first).exists() else args.source
        editor = FluxImageEditor()
        editor.edit(
            image=source_for_end,
            prompt=END_PROMPT,
            output_path=args.last,
            seed=args.seed,
        )
        editor.unload()
        print(f"Image saved to {args.last}")

    # Step 2: generate the video between both images.
    generator = VideoGenerator()
    generator.generate(
        first_image=args.first,
        last_image=args.last,
        prompt=VIDEO_PROMPT,
        output_path=args.output,
        num_frames=args.frames,
        num_inference_steps=args.steps,
        seed=args.seed,
    )
    print(f"Video saved to {args.output}")


if __name__ == "__main__":
    main()