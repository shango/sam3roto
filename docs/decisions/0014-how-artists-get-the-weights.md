# 0014: How artists get the SAM 3.1 weights

Date: 2026-10-20 (session 16). Status: **accepted by the project owner 2026-10-20: option C** ("Ok, then user will need to download and place the file manually, as instructed", after learning that Hugging Face needs an account and Meta's manual approval). No weights installer (A1, A2 dropped), no download in the app (B). Built in M2.7 (see "As built"). PRD 3, 11, 13, 15, 16, 17 and CLAUDE.md updated.

## Problem

The owner, after the first hands-on test: "The deployed app would need to either ship with weights or download them, or provide a working url for user to get them."

Today (PRD 11, 13; owner earlier on 2026-10-20): the weights are not in the app installer. A second, internal-only installer `SAM3Roto-Weights-sam3.1.exe` (M7, not built yet) puts them in `%LOCALAPPDATA%\SAM3Roto\models`, and Help > Weights setup copies them from a file the artist picks (the internal share). The app makes no network calls (CLAUDE.md hard constraint: fully offline at runtime) and asks for no Hugging Face token.

Facts checked on 2026-10-20:

- The checkpoint is `sam3.1_multiplex.pt` (3,502,755,717 bytes, SHA-256 `0567debe...41cb6`) in the Hugging Face repo `facebook/sam3.1` (`https://huggingface.co/facebook/sam3.1`, file listed by the Hugging Face API).
- The repo is gated with **manual** approval: each person signs in, fills a form (name, date of birth, country, affiliation, job title) and waits for Meta to approve. That is fine for the one person who mirrors the weights, not for every artist.
- The weights barely compress (model tensors), so they add about 3.5 GB to any installer that carries them.

## Options

**A1. Inside the app installer** (an optional component, on by default). One file for the artist. The installer grows by about 3.5 GB (Inno DiskSpanning, `.bin` slices beside the `.exe`), and every app update ships the weights again unless the update installer leaves them out.

**A2. The weights installer runs with the app installer (recommended).** The app installer looks for `SAM3Roto-Weights-sam3.1.exe` next to itself or on the studio share and runs it silently when the weights are missing or wrong. The artist runs one installer; app updates stay small and never touch the weights. Weights setup gets an "Install from the share" button already pointed at the share folder, keeping Choose file for other places.

**B. Download inside the app.** From Hugging Face: every artist needs an account, Meta's manual approval and a token in the app, and the app talks to the internet (breaks the offline rule). From an internal web server instead: no approval problem, but it is still network code in the app, and a file share already does the job.

**C. A working link in Weights setup.** A "Get the weights" link opens `https://huggingface.co/facebook/sam3.1` in the browser, with three steps: sign in and request access (Meta approves by hand, which can take a while), download `sam3.1_multiplex.pt`, then click Choose file. The app stays offline; the browser does the download.

## Recommendation

A2 for artists, plus C in the dialog for whoever sets up the share or works outside the studio. No in-app download (keeps the offline rule). Weights setup would read, top to bottom:

1. **Install from the share** (the share path set at install time; the button is hidden when none is set).
2. **Choose file...** (any copy of `sam3.1_multiplex.pt`).
3. **Get the weights** (the Hugging Face link and the three steps above).

Each path ends the same way as now: copied, SHA-256 checked, green "Installed and verified" with Next (built in M2.7).

## What approval unlocks

- C and the dialog layout can be built now on `m2-ui-shell` (small; no network code).
- A2 (or A1) is installer work in M7 and needs the share path (PRD 16 open item "Internal share path for weights and installers").
- B would need the owner to lift the offline rule in writing.

## As built (M2.7)

- `ui.weights.WeightsDialog` in three steps: 1. Open the Hugging Face page (`HF_URL`, in the browser through `open_url`); 2. Choose file (starts in Downloads), Install from Downloads (shown when `~/Downloads/sam3.1_multiplex.pt` exists and nothing verified is installed), Open folder (made first) with the folder path shown; 3. the check runs again when the dialog is activated and the file's size or modification time changed since the last check (a file moved in with Explorer), or with Check again; verified shows in green with Next.
- `core.preflight.WEIGHTS_FIX` points at Set up weights.
- Tests: `tests/unit/test_ui_preflight.py` (link and folder, manual copy checked on activation, Downloads).

## Questions for the owner (answered)

1. A2 (recommended), A1 (weights inside the app installer), B (download in the app) or C only?
2. Add the Hugging Face link to Weights setup now?
3. Is the studio share path for the weights known yet?
