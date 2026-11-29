import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.flux_image_editor import FluxImageEditor  # noqa: E402
from src.video_generator import VideoGenerator  # noqa: E402

STYLE = (
    "Keep exactly the same illustration style as the input image: a hand-drawn gothic "
    "comic-book caricature with bold black ink outlines, heavy cross-hatching, flat "
    "cel-shaded colors and a dark purple, crimson and gray palette. It must look like a "
    "drawn caricature, not a photo and not a realistic painting. Keep exactly the same "
    "monk: the same gaunt, elongated face with a bald head and thin gray hair on the "
    "sides, no beard, no horns, the same black hooded robe with a draped cowl, the same "
    "leather belt, the same holy book and red rosary in his hands and the same sandals. "
)

START_PROMPT = (
    STYLE
    + "Show him full body, walking calmly and looking ahead with a neutral, slightly "
    "curious expression. Place him at the edge of a dark enchanted forest at dusk, with "
    "thick low fog and faint green magical lights between the trees."
)

END_PROMPT = (
    STYLE
    + "Show him full body, walking, deep inside a dense, misty enchanted forest at dusk "
    "with faint green magical lights. Give him an exaggerated cartoon expression of mild "
    "fear and unease, not terror: slightly widened eyes, raised eyebrows, a tense wobbly "
    "mouth and a wary sideways glance, as if he heard something nearby. He is nervous "
    "but not screaming."
)

VIDEO_PROMPT = (
    "A hand-drawn gothic comic-book animation with bold black ink outlines and flat "
    "colors. The monk walks through a misty enchanted forest with green magical lights. "
    "He looks around nervously and gradually realizes he is lost, ending up worried and "
    "glancing sideways."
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
    args = parser.parse_args()

    # Step 1: create the start and end images from the normalized image.
    jobs = [
        (path, prompt)
        for path, prompt in ((args.first, START_PROMPT), (args.last, END_PROMPT))
        if args.regenerate or not Path(path).exists()
    ]
    if jobs:
        editor = FluxImageEditor()
        editor.edit_many(
            images=[args.source] * len(jobs),
            prompts=[prompt for _, prompt in jobs],
            output_paths=[path for path, _ in jobs],
            seed=args.seed,
        )
        editor.unload()
        for path, _ in jobs:
            print(f"Image saved to {path}")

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
