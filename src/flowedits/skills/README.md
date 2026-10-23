# flowedits skills

Each folder here is a **skill**: a `SKILL.md` file (YAML front matter with `name` and `description`, then
instructions), plus any resource files it links to (for example `references/*.md`). Claude Code and
Codex use the same format.

```
skills/
  flowedits/                     the core skill; its system_prompt.md is the server's MCP instructions
    SKILL.md
    system_prompt.md
  split-video-into-clips/
    SKILL.md
  transcribe-video/
    SKILL.md
  replace-or-remove-in-video/
    SKILL.md
    references/replacement-images.md
```

## Where skills show up

- **Every MCP client** (Claude Code, Claude Desktop, Codex, …): the server lists all skills in its
  instructions. The model reads them with the `read_skill(name)` tool, and they're also available as
  MCP resources at `flowedits://skills/<name>/<file>`. No install is needed; restart the MCP server
  after adding a skill.
- **Claude Code and Codex native skills:** run

  ```bash
  uv run flowedits-skills install          # links every skill into ~/.claude/skills and ~/.codex/skills
  uv run flowedits-skills list             # shows the skills and where they're installed
  uv run flowedits-skills uninstall        # removes only the links flowedits created
  ```

  Skills are **symlinked**, so editing a skill here updates it everywhere straight away. After you add
  a new skill folder, run `install` again.

## Adding a skill

1. Create `skills/<your-skill-name>/SKILL.md`. The name uses lowercase letters, digits and hyphens.

   ```markdown
   ---
   name: your-skill-name
   description: What it does and when to use it (this is how the model decides to load it).
   ---

   # Steps
   1. ...
   ```

2. Put any extra material (examples, reference tables, templates) next to it and link to it from
   `SKILL.md` with a relative path.
3. Run `uv run flowedits-skills install`, then restart the MCP server.

You can also keep skills outside this repo: set `FLOWEDITS_SKILLS_DIRS` to one or more folders,
separated by `:`. The server and the installer both include them.
