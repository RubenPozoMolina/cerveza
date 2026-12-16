import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.flux_image_editor import FluxImageEditor  # noqa: E402
from scripts.common import NORMALIZED_DIR, build_prompt, load_characters  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description="Normalize characters: front-facing epic fantasy 3D animated "
        "characters on a dark background with green mist and magical lights."
    )
    parser.add_argument(
        "names",
        nargs="*",
        help="file names (without extension) of the characters to process, e.g. axel monk; "
        "all characters in input/characters.json by default",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()

    characters = load_characters(args.names)
    images, prompts, outputs = [], [], []
    for character in characters:
        source = ROOT / character["path"]
        if not source.exists():
            raise SystemExit(f"Source image not found: {source}")
        images.append(source)
        prompts.append(build_prompt(character))
        outputs.append(NORMALIZED_DIR / f"{source.stem}.png")

    editor = FluxImageEditor()
    editor.edit_many(
        images=images,
        prompts=prompts,
        output_paths=outputs,
        num_inference_steps=args.steps,
        seed=args.seed,
    )
    for output in outputs:
        print(f"Image saved to {output}")


if __name__ == "__main__":
    main()