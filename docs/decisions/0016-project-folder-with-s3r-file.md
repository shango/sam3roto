# 0016: A project folder with an `.s3r` project file

Date: 2026-10-21 (session 19). Status: **accepted by the owner 2026-10-21** with the recommended defaults ("old projects converted in place, folder name kept"). Built in session 19 (see "As built").

## Problem

The owner, during the M2 exit test (2026-10-21): "A new project should create a folder with an s3r file inside. This could be the inventory and the setup params of the project. When user wants to re-open the project, they go into the folder that was created upon project creation, and select the project file."

Today (PRD 8, schema 2) the project **is** a folder named `shot_name.s3r/` holding `project.json`, `prompts.jsonl`, `masks.sqlite`, `splines/`, `cache/`, `exports/` and `logs/`. File > Open asks for a folder, which is unusual for artists: in Nuke, Silhouette and 3DEqualizer they open a file.

## Proposal

```
sh010/                    the project folder, made by New project
  sh010.s3r               the project file: what project.json holds today (JSON)
  prompts.jsonl           unchanged
  masks.sqlite            unchanged
  splines/  cache/  exports/  logs/  project.lock
```

- **New project** asks for a location and a name (default: the shot name from the plate) and creates `<location>/<name>/<name>.s3r` with everything else beside it. A folder that already holds a project is refused.
- **File > Open** shows `SAM 3 Roto project (*.s3r)` files; the artist goes into the folder and picks the file. Open recent, the command line (`sam3roto sh010/sh010.s3r`) and the CLI (`sam3roto-cli segment D:/sh010/sh010.s3r`) take the file. A folder still works where a path is typed (the one `.s3r` inside it is used), so scripts and tests keep working.
- **Format:** `schema_version` 3; the JSON content is unchanged, only its file name and place. Migration and a fixture as CLAUDE.md rule 3 requires: an old project (a folder with `project.json`) is converted in place when it is opened: `project.json` becomes `<folder name without .s3r>.s3r` in the same folder, written atomically before `project.json` is removed. The folder keeps its name (renaming a folder the artist may have bookmarked or a script may name is the artist's choice), so `plates/ELOT0191_b3mix.s3r/ELOT0191_b3mix.s3r` after conversion.
- **Later, with the installer (M7):** the installer can register `.s3r` so a double-click opens the project in the app.

PRD 8 (layout), 11 (File menu), 12 (lock), 14 (fixtures) and CLAUDE.md "Storage" change with it.

## Questions for the owner

1. Layout and naming as above (folder and file share the project name)?
2. Old projects converted in place on open, folder name kept?

## As built (session 19)

- `core.project`: `SCHEMA_VERSION` 3, `project_file(folder)` (the one `.s3r` file in the folder, else `<folder name>.s3r`, a trailing `.s3r` dropped from the folder name; several are refused), `project_folder(path)` (a file stands for its folder), `is_project`, `convert_layout`. `Project.save` writes the `.s3r` file and removes a leftover `project.json`; `Project.load` takes the folder or the file and reads `project.json` for a project from before. Migration 2 to 3 changes only the version; golden fixture `tests/fixtures/project_v3/project_v3.s3r`.
- App: File > Open picks a `.s3r` file (or a `project.json`); opening converts a project from before after taking its lock, and the guide line says to open the `.s3r` file next time; the title shows the file's name. New project has Location and Name (default the shot's name, or `<shot>_roto` when a folder of that name is already there, as with a plate folder named after the shot) and shows the path it creates; names with `\ / : * ? " < > |` are refused. Open recent still lists folders (`recent_projects.json` version 1 unchanged).
- CLI: `new PATTERN FOLDER` makes the folder and `<folder name>.s3r`; `segment` and `export` take the folder or the file. The engine's `session.open` takes either.
- Not done: the installer's `.s3r` file association (M7).
