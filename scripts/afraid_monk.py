import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.flux_image_editor import FluxImageEditor  # noqa: E402


def main():
    editor = FluxImageEditor()
    editor.edit(
        image=ROOT / "input" / "origin" / "monk.jpeg",
        prompt=(
            "Keep exactly the same illustration style as the input image: a hand-drawn "
            "gothic comic-book illustration with bold black ink outlines, heavy "
            "cross-hatching, flat cel-shaded colors and a dark purple, crimson and gray "
            "palette. It must look like a drawn caricature, not a photo and not a "
            "realistic painting. Keep the same monk: the same gaunt, elongated face with "
            "a bald head and thin gray hair on the sides, the same black hooded robe with "
            "a draped cowl, the same leather belt, the same holy book and red rosary in "
            "his hand, the same sandals and the same walking pose. Move him from the "
            "cloister into a dense, misty forest, drawn in the same ink-and-cel comic "
            "style, with a few stormy purple touches. Give him an exaggerated cartoon "
            "caricature expression of mild fear and unease, not terror: slightly "
            "widened eyes, raised eyebrows, a tense wobbly mouth and a wary sideways "
            "glance, as if he heard something nearby. He is nervous but not screaming."
        ),
        output_path=ROOT / "output" / "afraid_monk.jpeg",
        seed=42,
    )
    print(f"Image saved to {ROOT / 'output' / 'afraid_monk.jpeg'}")


if __name__ == "__main__":
    main()
