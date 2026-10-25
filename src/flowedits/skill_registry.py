"""Skills: SKILL.md folders that teach the model how to use flowedits.

The same folders serve three purposes:
  * the server lists them in its MCP instructions and serves them (read_skill tool + resources),
    so every MCP client sees them with no install step;
  * `flowedits-skills install` symlinks them into ~/.claude/skills and ~/.codex/skills, where
    Claude Code and Codex load them as native skills;
  * skills/flowedits/system_prompt.md is the server's MCP instructions.

Extra skill folders can live anywhere listed in FLOWEDITS_SKILLS_DIRS (os.pathsep-separated).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_SKILLS = Path(__file__).resolve().parent / "skills"
SYSTEM_PROMPT = PACKAGE_SKILLS / "flowedits" / "system_prompt.md"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
TEXT_EXTS = {".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".toml"}


@dataclass
class Skill:
    name: str
    description: str
    path: Path
    files: list[str] = field(default_factory=list)  # resource files, relative to path

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description, "files": self.files}


def skill_roots() -> list[Path]:
    roots = [PACKAGE_SKILLS]
    for extra in os.environ.get("FLOWEDITS_SKILLS_DIRS", "").split(os.pathsep):
        if extra.strip():
            p = Path(extra).expanduser().resolve()
            if p.is_dir() and p not in roots:
                roots.append(p)
    return roots


def parse_front_matter(text: str) -> tuple[dict, str]:
    """Minimal YAML front matter: `key: value` lines between --- markers."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    meta = {}
    for line in text[3:end].strip().splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip().strip("'\"")
    return meta, text[end + 4:].lstrip("\n")


def discover() -> dict[str, Skill]:
    """All skills by name; the first root wins on duplicate names."""
    skills: dict[str, Skill] = {}
    for root in skill_roots():
        for skill_md in sorted(root.glob("*/SKILL.md")):
            meta, _ = parse_front_matter(skill_md.read_text())
            name = meta.get("name") or skill_md.parent.name
            if name in skills or not _NAME_RE.match(name):
                continue
            files = sorted(str(p.relative_to(skill_md.parent)) for p in skill_md.parent.rglob("*")
                           if p.is_file() and p.name != "SKILL.md" and p.suffix.lower() in TEXT_EXTS)
            skills[name] = Skill(name, meta.get("description", ""), skill_md.parent, files)
    return skills


def system_prompt() -> str:
    return SYSTEM_PROMPT.read_text()


def instructions() -> str:
    """MCP server instructions: the system prompt plus the list of available skills."""
    lines = [system_prompt().rstrip(), "", "## Skills", "",
             "Task recipes. Call `read_skill(name)` for the full steps when a request matches one:", ""]
    for s in discover().values():
        if s.name != "flowedits":
            lines.append(f"- `{s.name}`: {s.description}")
    return "\n".join(lines) + "\n"


def read_skill(name: str | None = None, file: str | None = None) -> dict:
    skills = discover()
    if not name:
        return {"skills": [s.to_dict() for s in skills.values()],
                "next_steps": "Call read_skill(name) for a skill's instructions."}
    skill = skills.get(name)
    if skill is None:
        raise ValueError(f"unknown skill {name!r}; available: {', '.join(skills)}")
    target = (skill.path / (file or "SKILL.md")).resolve()
    if skill.path.resolve() not in target.parents or not target.is_file():
        raise ValueError(f"{file!r} is not a file of skill {name!r}; files: {', '.join(skill.files) or 'none'}")
    meta, body = parse_front_matter(target.read_text())
    return {"skill": name, "file": file or "SKILL.md", "content": body if not file else target.read_text(),
            "other_files": [f for f in skill.files if f != file],
            "hint": "Linked files can be read with read_skill(name, file=...)."}


# ---- installer -------------------------------------------------------------------


def client_dirs() -> dict[str, Path]:
    claude = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")).expanduser()
    codex = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).expanduser()
    return {"claude": claude / "skills", "codex": codex / "skills"}


def _ours(link: Path) -> bool:
    """A symlink this installer created (points into one of the skill roots)."""
    if not link.is_symlink():
        return False
    target = Path(os.path.realpath(link))
    return any(root == target or root in target.parents for root in skill_roots())


def install(clients: list[str]) -> list[str]:
    report = []
    for client in clients:
        dest_root = client_dirs()[client]
        dest_root.mkdir(parents=True, exist_ok=True)
        for skill in discover().values():
            dest = dest_root / skill.name
            if dest.is_symlink() and _ours(dest):
                dest.unlink()
            elif dest.exists() or dest.is_symlink():
                report.append(f"skip   {client}: {dest} already exists and is not a flowedits link")
                continue
            dest.symlink_to(skill.path.resolve(), target_is_directory=True)
            report.append(f"linked {client}: {dest} -> {skill.path.resolve()}")
        for stale in dest_root.iterdir():
            if _ours(stale) and stale.name not in discover() and not stale.exists():
                stale.unlink()
                report.append(f"removed {client}: {stale} (skill no longer exists)")
    return report


def uninstall(clients: list[str]) -> list[str]:
    report = []
    for client in clients:
        root = client_dirs()[client]
        if not root.is_dir():
            continue
        for entry in root.iterdir():
            if _ours(entry):
                entry.unlink()
                report.append(f"removed {client}: {entry}")
    return report


def package(out_dir: Path) -> list[Path]:
    """One ZIP per skill for the Claude app (Settings > Capabilities > Skills > Upload skill).

    The app (Claude Desktop / claude.ai) doesn't read ~/.claude/skills; it only shows uploaded
    skills. Each ZIP holds the skill folder at its root: <name>/SKILL.md plus its resource files.
    """
    import zipfile

    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for skill in discover().values():
        archive = out_dir / f"{skill.name}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(skill.path.rglob("*")):
                rel = path.relative_to(skill.path)
                if path.is_file() and not any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                    zf.write(path, f"{skill.name}/{rel.as_posix()}")
        made.append(archive)
    return made


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flowedits-skills", description="Manage flowedits skills for Claude Code "
                                     "and Codex.")
    parser.add_argument("command", choices=["list", "install", "uninstall", "package"],
                        help="install/uninstall: Claude Code + Codex skill folders; package: ZIPs to upload in "
                             "the Claude app (Settings > Capabilities > Skills)")
    parser.add_argument("--out", default="dist/claude-app-skills", help="package: output folder")
    parser.add_argument("--claude", action="store_true", help="only Claude Code (~/.claude/skills)")
    parser.add_argument("--codex", action="store_true", help="only Codex (~/.codex/skills)")
    args = parser.parse_args(argv)
    clients = [c for c, on in (("claude", args.claude), ("codex", args.codex)) if on] or ["claude", "codex"]

    if args.command == "package":
        for archive in package(Path(args.out).expanduser().resolve()):
            print(f"built {archive}")
        print("Upload each ZIP in the Claude app: Settings > Capabilities > Skills > Upload skill.")
        return 0
    if args.command == "list":
        dirs = client_dirs()
        for s in discover().values():
            where = [c for c in clients if (dirs[c] / s.name).is_symlink() and _ours(dirs[c] / s.name)]
            print(f"{s.name:28} installed: {', '.join(where) or '-':14} {s.path}")
        return 0
    for line in (install if args.command == "install" else uninstall)(clients):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
