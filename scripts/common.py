import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.style_guide import StyleGuide  # noqa: E402

NORMALIZED_DIR = ROOT / "input" / "normalized"
CHARACTERS_FILE = ROOT / "input" / "characters.json"
SCREENPLAY_FILE = ROOT / "input" / "screenplay.json"

# The visual style and the setting of the film live in a markdown file, outside of the
# code: `input/style.md`. Edit that file to change the look of every generated asset.
STYLE_GUIDE = StyleGuide.load()

# Shared visual style for every generated asset, so images and videos stay consistent
# across the whole project. Composed from the "base style" section of the style guide.
STYLE = STYLE_GUIDE.fragment("base style").strip()

# Used by the character sheets: the background must stay an empty void so the character
# is easy to reuse across shots.
TAIL_CONSTRAINTS = "No buildings, no trees, no ground details, no text."

# Used by the film frames: here the scenery is the point, only the overlay text is banned.
# Composed from the "negative" section of the style guide.
FILM_TAIL_CONSTRAINTS = STYLE_GUIDE.fragment("negative").strip()

PROMPT_TEMPLATE = (
    "Transform the character from the input image into a {style} "
    "Keep the same face, hair, beard (or lack of beard), outfit, colors and any held "
    "instrument or object as in the input image. "
    "Show the full body, standing and facing the camera straight on, in an epic, heroic "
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


def build_prompt(character: dict, style: str = STYLE) -> str:
    return PROMPT_TEMPLATE.format(
        style=style, features=character["features"], horns=HORNS[character["horns"]]
    )


RUN_DIR_PATTERN = re.compile(r"^run_(\d+)$")


def next_run_dir(base: str | Path) -> Path:
    """Create and return the folder of a new run: `<base>/run_0001`, `run_0002`, ...

    The number grows with every execution, so the folder with the highest number always
    holds the latest output. Other files and folders inside `base` are ignored.
    """
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    numbers = [
        int(match.group(1))
        for path in base.iterdir()
        if path.is_dir() and (match := RUN_DIR_PATTERN.match(path.name))
    ]
    number = max(numbers, default=0) + 1
    while True:
        run_dir = base / f"run_{number:04d}"
        try:
            run_dir.mkdir()
        except FileExistsError:
            number += 1
            continue
        return run_dir


def load_screenplay(path: str | Path | None = None) -> dict:
    """Read the film script (scenes and shots) from `input/screenplay.json`."""
    screenplay_file = Path(path) if path else SCREENPLAY_FILE
    return json.loads(screenplay_file.read_text(encoding="utf-8"))


def load_characters(names: list[str] | None) -> list[dict]:
    characters = json.loads(CHARACTERS_FILE.read_text(encoding="utf-8"))
    if names:
        wanted = {name.lower() for name in names}
        characters = [c for c in characters if Path(c["path"]).stem.lower() in wanted]
        if not characters:
            raise SystemExit(f"No character matches: {', '.join(names)}")
    return characters