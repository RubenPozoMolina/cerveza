import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.flux_image_editor import FluxImageEditor  # noqa: E402
from scripts.common import TAIL_CONSTRAINTS, build_prompt, load_characters

MOOD = (
    "Replace the confident expression with an exaggerated cartoon caricature expression "
    "of mild fear and unease, not terror: slightly widened eyes, raised eyebrows, a "
    "tense wobbly mouth and a wary sideways glance, as if he heard something nearby. "
    "He is nervous but not screaming. Keep the same epic, heroic fantasy pose."
)


def main():
    parser = argparse.ArgumentParser(
        description="Afraid monk: normalized character style with a mild fear expression."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()

    characters = load_characters(["monk"])
    monk = characters[0]

    source = ROOT / monk["path"]
    if not source.exists():
        raise SystemExit(f"Source image not found: {source}")

    base_prompt = build_prompt(monk)
    # Insert the mood clause before the final negative constraints so they stay
    # at the end of the prompt.
    prompt = base_prompt.replace(
        TAIL_CONSTRAINTS, MOOD + " " + TAIL_CONSTRAINTS
    )

    output = ROOT / "output" / "afraid_monk.png"
    editor = FluxImageEditor()
    editor.edit(
        image=source,
        prompt=prompt,
        output_path=output,
        num_inference_steps=args.steps,
        seed=args.seed,
    )
    print(f"Image saved to {output}")


if __name__ == "__main__":
    main()