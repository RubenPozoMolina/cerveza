import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

NORMALIZED_DIR = ROOT / "input" / "normalized"
CHARACTERS_FILE = ROOT / "input" / "characters.json"

PROMPT_TEMPLATE = (
    "Transform the character from the input image into a stylized 3D animated "
    "character, like a modern 3D animated feature film (Pixar / DreamWorks style). "
    "{features} {horns} Keep the same face, hair, beard (or lack of beard), outfit, "
    "colors and any held instrument or object as in the input image. The result must "
    "be a fully 3D rendered character with smooth stylized surfaces, soft studio "
    "lighting, rounded appealing shapes and slightly exaggerated cartoon proportions: "
    "not a flat drawing, not a photo and not a realistic painting. Show the full body, "
    "standing and facing the camera straight on, in an epic, heroic fantasy pose with "
    "a confident expression, with enhanced fantasy details on the outfit. Remove the "
    "original scenery completely: the background is an empty, plain dark charcoal "
    "void, with only swirling low green mist around the feet and soft glowing green "
    "magical lights and sparks floating around the character, casting a green rim "
    "light. No buildings, no trees, no ground details, no text."
)

HORNS = {
    True: "",
    False: "The character has NO horns of any kind: the head is hornless.",
}

TAIL_CONSTRAINTS = "No buildings, no trees, no ground details, no text."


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