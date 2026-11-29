"""Skills: SKILL.md files with name/description frontmatter, loaded on demand."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse the minimal YAML frontmatter Argus uses.

    Supports single-line values and block scalars (`>`, `>-`, `|`, `|-`),
    which is what agent-style SKILL.md files commonly use for multi-line
    descriptions. Nested mappings are ignored: only top-level keys are read.
    """
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = next((i for i in range(1, len(lines)) if lines[i].strip() in ("---", "...")), None)
    if end is None:
        return {}, text

    meta: dict[str, str] = {}
    key: str | None = None
    style: str | None = None
    buf: list[str] = []

    def flush() -> None:
        nonlocal key, style, buf
        if key is None:
            return
        if style == "literal":
            value = "\n".join(buf).strip("\n")
        else:
            # Folded block: join lines with spaces, keep paragraph breaks.
            paragraphs: list[str] = []
            current: list[str] = []
            for line in buf:
                if line == "":
                    if current:
                        paragraphs.append(" ".join(current))
                        current = []
                else:
                    current.append(line.strip())
            if current:
                paragraphs.append(" ".join(current))
            value = "\n".join(paragraphs)
        meta[key] = value
        key, style, buf = None, None, []

    for line in lines[1:end]:
        if key is not None and style is not None and (
            line.startswith(" ") or line.startswith("\t")
        ):
            buf.append(line.strip())
            continue
        if key is not None and style is not None and line.strip() == "":
            buf.append("")
            continue
        if key is not None:
            flush()
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or line.startswith((" ", "\t")):
            continue
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip()
        if v in (">", ">-", ">+", "|", "|-", "|+"):
            key = k
            style = "literal" if v.startswith("|") else "folded"
            buf = []
        else:
            meta[k] = v.strip().strip('"').strip("'")
    flush()

    body = "\n".join(lines[end + 1:]).lstrip("\n")
    return meta, body


@dataclass
class Skill:
    name: str
    description: str
    path: Path

    def body(self) -> str:
        return parse_frontmatter(self.path.read_text())[1]


class SkillLibrary:
    def __init__(self, dirs: list[Path]):
        self._skills: dict[str, Skill] = {}
        # Earlier dirs win, so project skills override user skills.
        for d in reversed(dirs):
            for f in sorted(d.glob("*/SKILL.md")) if d.is_dir() else []:
                if f.parent.name.startswith("."):
                    continue
                meta, _ = parse_frontmatter(f.read_text())
                name = meta.get("name") or f.parent.name
                self._skills[name] = Skill(name, meta.get("description", ""), f)

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def names(self) -> list[str]:
        return sorted(self._skills)

    def all(self) -> list[Skill]:
        return [self._skills[n] for n in self.names()]

    def index(self) -> str:
        return "\n".join(f"- {s.name}: {s.description}" for s in self.all())
