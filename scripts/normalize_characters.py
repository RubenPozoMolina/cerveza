import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.flux_image_editor import FluxImageEditor  # noqa: E402

NORMALIZED_DIR = ROOT / "input" / "normalized"
CHARACTERS_FILE = ROOT / "input" / "characters.json"

PROMPT_TEMPLATE = (
    "Redraw the character from the input image as a standalone character sheet "
    "illustration. {features} {horns} Keep the same face, hair, beard (or lack of "
    "beard), outfit, colors and any held instrument or object as in the input image. "
    "Keep the same hand-drawn gothic comic-book style with bold black ink outlines, "
    "cross-hatching and flat cel-shaded colors. It must be a drawn caricature with "
    "slightly exaggerated proportions, not a photo and not a realistic painting. Show "
    "the full body, standing and facing the camera straight on, in an epic, heroic "
    "fantasy pose with a confident expression, with enhanced fantasy details on the "
    "outfit. Remove the original scenery completely: the background is an empty, plain "
    "dark charcoal void, with only swirling low green mist around the feet and soft "
    "glowing green magical lights and sparks floating around the character, casting a "
    "green rim light. No buildings, no trees, no ground details, no text."
)

HORNS = {
    True: "",
    False: "The character has NO horns of any kind: the head is hornless.",
}


def build_prompt(character: dict) -> str:
    return PROMPT_TEMPLATE.format(
        features=character["features"], horns=HORNS[character["horns"]]
    )


def load_characters(names: list[str] | None) -> list[dict]:
    characters = json.loads(CHARACTERS_FILE.read_text(encoding="utf-8"))
    if names:
        wanted = {name.lower() for name in names}
        characters = [c for c in characters if Path(c["path"]).stem.lower() in wanted]
        if not characters:
            raise SystemExit(f"No character matches: {', '.join(names)}")
    return characters


def main():
    parser = argparse.ArgumentParser(
        description="Normalize characters: front-facing epic fantasy caricatures "
        "on a dark background with green mist and magical lights."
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
