"""Read the visual style guide (a markdown file) into prompt fragments.

The style guide is plain markdown (default: `input/style.md`) with `##` sections.
Each section becomes a prompt fragment whose name is the section title lowercased:

    ## Base style  ->  StyleGuide.styles["base style"]

This keeps the style and the setting of the film outside of the Python code: change
the markdown and every script picks the new wording on the next run.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STYLE_GUIDE = ROOT / "input" / "style.md"

_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


class StyleGuide:
    """Prompt fragments parsed from a markdown style guide."""

    def __init__(self, sections: dict[str, str]):
        self.sections = sections

    @classmethod
    def load(cls, path: str | Path | None = None) -> "StyleGuide":
        """Parse the markdown style guide; an empty guide is used when the file is missing."""
        guide_path = Path(path) if path else DEFAULT_STYLE_GUIDE
        if not guide_path.exists():
            return cls({})
        return cls(parse_sections(guide_path.read_text(encoding="utf-8")))

    def fragment(self, *names: str) -> str:
        """Join the named sections into one prompt fragment, in the given order.

        Raises SystemExit listing the available sections when a name is missing.
        """
        missing = [name for name in names if name.lower() not in self.sections]
        if missing:
            raise SystemExit(
                f"Style guide is missing the section(s): {', '.join(missing)}. "
                f"Available sections: {sorted(self.sections)}"
            )
        parts = []
        for name in names:
            text = self.sections[name.lower()].strip()
            if text:
                parts.append(text)
        return " ".join(parts) + " "

    def prefix(self) -> str:
        """A single lead-in sentence to paste at the start of every prompt."""
        return "Render everything in the same style: " if self.sections else ""


def parse_sections(text: str) -> dict[str, str]:
    """Split a markdown document into `{section title lowercased: body}`.

    A section body runs from its `##` heading to the next `##` heading or end of
    the document. Headings are case-insensitive; the first section wins on
    duplicates.
    """
    sections: dict[str, str] = {}
    matches = list(_SECTION_RE.finditer(text))
    for index, match in enumerate(matches):
        name = match.group(1).strip().lower()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        if name and name not in sections:
            sections[name] = body
    return sections