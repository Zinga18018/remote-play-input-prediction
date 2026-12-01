# Recording one hour of GTA V for this project

This note is written for a friend or helper who just needs a clean process to follow.

## Goal

We want **machine-learning-ready data**:

- gameplay frames,
- controller outputs,
- timestamps,
- and multiple separate sessions.

We do **not** need cinema-quality video for the model.
We need **consistent, synchronized data**.

---

## Best software options

### Option 1 — This repository's recorder
Use this if the data is mainly for training the model.

**Pros**
- gameplay frames and controller outputs are recorded together,
- timestamps are already aligned,
- no manual syncing step later.

**Cons**
- not a polished video recorder,
- frames are saved in a compact training-friendly format rather than as a beautiful video file.

### Option 2 — OBS Studio in parallel
Use this if you also want a human-viewable reference video.

**Pros**
- high-quality full-resolution video,
- easy to review manually.

**Cons**
- OBS alone does not give you synchronized controller logs,
- you still need this repo for ML-ready controller data.

### Recommendation

Use **both** if you can:

- **this repo** for synchronized ML data,
- **OBS** for a nice reference video.

---

## Recording plan

Please do **12 recordings of 5 minutes each** instead of one massive one-hour file.

Why this helps:

- safer if anything crashes,
- easier to inspect,
- better for train / validation / test splits,
- and friendlier on memory.

Suggested folder:

```text
recordings/gta_hour/
  drive01.npz
  drive02.npz
  ...
  drive12.npz
```

---

## Before recording

### 1. Install the capture dependencies

```powershell
pip install -e ".[capture]"
```

### 2. Check that the controller is detected

```powershell
remoteplay gamepads
```

### 3. Inspect controller axes

```powershell
remoteplay inspect-pad --index 0
```

Move each stick and trigger and note which axis values change.

### 4. Create a local mapping file

Copy:

```text
controller.example.json -> controller.local.json
```

Then edit it for the actual controller.

---

## Example manual recording command

```powershell
remoteplay record recordings/gta_hour/drive01.npz --region 0 0 1280 720 --seconds 300 --mapping controller.local.json
```

Where the region means:

- `0` = left pixel
- `0` = top pixel
- `1280` = width
- `720` = height

Use the game-only part of the screen.
Do not include browser tabs, chats, Discord overlays, or private windows.

---

## Easiest way: use the helper script

### PowerShell

```powershell
powershell -ExecutionPolicy Bypass -File scripts/record_gta_hour.ps1 -RegionLeft 0 -RegionTop 0 -RegionWidth 1280 -RegionHeight 720 -Mapping controller.local.json -OutputFolder recordings/gta_hour
```

### Bash

```bash
bash scripts/record_gta_hour.sh 0 0 1280 720 controller.local.json recordings/gta_hour
```

These helpers automatically record twelve 5-minute chunks.

---

## What kind of driving is best?

For the first experiment, try to keep it focused.

Good starting scenarios:

- normal city driving,
- highway driving,
- making turns at intersections,
- braking near traffic,
- following roads rather than chaotic freestyle driving.

That gives the model a better chance of finding learnable short-term patterns.

---

## Best practices

- Use the same controller during the whole collection session.
- Try to keep frame rate stable.
- Prefer borderless or windowed mode if capture behaves oddly.
- If possible, use wired internet for the actual remote gaming session.
- If using OBS too, start both recordings before driving.
- Keep notes if a recording had weird issues.

---

## What to send back afterward

If the recording is complete, the most useful files are:

- the `.npz` session files from this repo,
- the controller mapping file used,
- optional OBS video files,
- and a short note about the setup.

Example note:

> DualSense controller, Moonlight session, 1280x720 capture region, twelve 5-minute drives, GTA V story mode driving.

That will make the dataset much easier to interpret later.
