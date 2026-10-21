# 0016: A project folder with an `.s3r` project file

Date: 2026-10-21 (session 19). Status: **proposed**, waiting for the owner.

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
