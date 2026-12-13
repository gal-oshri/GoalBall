# Running the tracking POC on a match

This is the step-by-step for taking a new match from raw files to an accuracy
table. For how each step works inside, see [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

All commands are run from one of two folders. Every block says which.

- **project root**: the folder holding both `goalball-thrower-id/` and `tracking_poc/`
- **`goalball-thrower-id/`**: production's own setup and labelling tools

## What you need per match

| input | where it comes from |
|---|---|
| the match video | Drive. Any of `.mp4 .mov .mkv .avi` |
| a throws file (`*_Throws_data_predicted.csv` / `.xlsx`) | the upstream throw detector: one row per throw with its start time |

The production thrower model (`Model Weights/best.pt`) and the pose model
(`yolov8m-pose.pt`, downloaded automatically on first use) are shared by all
matches.

## The flow at a glance

```
 throws file ──► [0 import]  games/<g>/throws.csv + game.json
 video       ──► [1 place]   games/<g>/video.*
                 [2 court]   set_court.py      ──► games/<g>/court.json        (~10 s, by hand)
                 [3 gallery] build_gallery.py  ──► games/<g>/gallery/          (~5-15 min, by hand)
                 [4 run]     run_game.py       ──► production + detection + tracking + comparison
                 [5 label]   label_throwers.py ──► games/<g>/labels.csv        (~12 min per 100 throws, by hand)
                 [6 score]   run_game.py again ──► accuracy table, McNemar vs production
```

Steps 4 and 5 are independent: label in a second terminal while step 4 runs.

## Step 0. Create the game folder

From the **project root**:

```bash
python3 tracking_poc/games/new_game.py <game> --throws <path/to/throws.csv|.xlsx> --teams <TEAM1> <TEAM2> --half2 MM:SS
```

- `<game>`: a short folder name, e.g. `isr_can`. Every later command uses it.
- `--teams`: the two teams, as written in the throws file.
- `--half2`: when the teams change ends. Leave it out for a clip with one half.

This makes `tracking_poc/games/<game>/` with:

- `original/`: the untouched input file
- `throws.csv`: a cleaned copy. Times like `25:26:00` become `25:26`, and a file path pasted into the team columns is removed.
- `game.json`: the config in production's format. It sets the video, throws, court, gallery and labels paths, `half2_start` and the roster.

**Check `game.json` before going on:**

- `half2_start`: the time the teams change ends (`"MM:SS"`). If it is missing,
  the whole match is treated as one half. If it is wrong, every half-2
  zone is mirrored wrong. The gallery step (3) shows you frames at this time,
  which is the easiest way to check it.
- `roster`: placeholders `<TEAM>-A/B/C`. IDs 1-3 are the first team, 4-6 the
  second. Rename the players if you like. Decide which real player is A, B
  and C (for example by jersey number) and keep to it.

## Step 1. Put the video in the folder

```
tracking_poc/games/<game>/video.mp4
```

`game.json` expects `video.mp4`. For another name or extension (`.mov`, …),
change its `video` line: production's tools read that line. The POC scripts
also accept any single video file in the folder.
Check every folder with, from the **project root**:

```bash
python3 tracking_poc/run_game.py --list
```

## Step 2. Mark the court

From **`goalball-thrower-id/`**:

```bash
python3 scripts/set_court.py --config ../tracking_poc/games/<game>/game.json
```

Click the four corners of the playing surface: the wooden area between the
goal lines, not the side aprons. Press Enter. This homography is what turns every
pixel into court metres.

## Step 3. Tag the gallery (home zones)

From **`goalball-thrower-id/`**:

```bash
python3 scripts/build_gallery.py --config ../tracking_poc/games/<game>/game.json --half 1
```

Draw a box around a player, then press their number (1-6). Aim for 5 per player, then press
**h** and do 5 per player in half 2.

- **Keep each ID on the same person in both halves.** The teams change ends,
  so player A is at the other end in half 2. Swapping two IDs between halves
  swaps their home zones and ruins every answer for them.
- Tag only the six starting players.
- Draw tight boxes with the feet included. The bottom edge is the floor point.
- Tag players where they usually lie or throw from, not mid-run.

At the end it prints which team is at which end in each half. If that's swapped
against the video, `half2_start` is wrong.

Two clips from the same camera can share a court and gallery: point
`court_file` and `gallery_dir` in the second clip's `game.json` at the first
one's, and skip steps 2 and 3.

## Step 4. Run production and the POC

From the **project root**:

```bash
python3 tracking_poc/run_game.py <game>
```

| step | what | time (M4 Pro) | output in `games/<game>/` |
|---|---|---|---|
| check | video, court, gallery present? Stops with instructions if not | – | – |
| production | `predict_throwers.py`, the baseline | ~5 min | `out/production_rerun.json` |
| detect | pose + thrower detector + MOG2 on each throw's window | ~6 s per throw, ~20 min per match | `cache/dets/throw_N.pkl` |
| track | all five arms | ~1 min | `out/poc_predictions_default.json` |
| compare | votes, scores, per-throw table | seconds | `out/answers_default.csv` |

Every step is skipped when its output exists, so re-running is cheap and safe.
Detection resumes where it stopped if interrupted.

Flags:

| flag | does |
|---|---|
| `--redo production,detect,track` | re-run those steps even if done (e.g. after fixing `half2_start` or the gallery: `--redo production,track`) |
| `--skip-production` | POC only |
| `--video` | also render the whole-match tracker video (slow: about as long as detection again) |
| `--list` | show every game folder and whether its video is present |

The `reid.py` "divide by zero / overflow in matmul" warnings during the
production step are harmless.

Without labels, the comparison prints how often each pair of arms agrees.
That shows where they differ, not who is right.

## Step 5. Label who really threw

From **`goalball-thrower-id/`** (a second terminal is fine while step 4 runs):

```bash
python3 scripts/label_throwers.py --config ../tracking_poc/games/<game>/game.json --half auto
```

| key | does |
|---|---|
| 1-6 | this player threw it (moves on) |
| 0 / u | not sure: left out of every score. Better than guessing |
| SPACE, a / d | play/pause, step a frame |
| b / n | previous / next throw without labelling |
| q | quit. Everything is saved after every key |

To continue later without redoing finished throws:

```bash
python3 scripts/label_throwers.py --config ../tracking_poc/games/<game>/game.json --half auto --skip-labelled
```

**Label in order, all throws, both halves.** Don't pick the throws where the
methods disagree; that slants every score. Half 2 matters: it is
production's weak half.

## Step 6. Score

From the **project root**:

```bash
python3 tracking_poc/run_game.py <game>
```

Only the comparison runs again. It prints:

1. **Accuracy per arm**: thrower %, team %, half 1, half 2.
2. **Paired vs production (McNemar exact)**: for each arm, the throws only it got
   right / the throws only production got right / p. Below 0.05 = a real
   difference. Above = could be noise.
3. Detector-located vs fallback throws, for production, position and slot.

Open `out/answers_default.csv` to see every throw with its label and every
arm's answer side by side, to look at the misses.

## Looking at it

From the **project root**:

```bash
python3 tracking_poc/render_game.py --game <game>
```

This renders the whole match to `games/<game>/out/game_ocsort_0000_end.mp4`. It shows:

- a box per track, dashed while coasting;
- a red THROWER box;
- the live name guess;
- a court minimap;
- a HUD with the label, production's answer and the POC's answer.

Use `--start MM:SS --end MM:SS` for a part of it.

```bash
python3 tracking_poc/render_throw.py throw_12 --game <game>
```

This shows one throw through the custom slot tracker.

## When something goes wrong

| symptom | cause / fix |
|---|---|
| `can't open file 'scripts/...'` | run production tools from `goalball-thrower-id/`, with `../tracking_poc/games/...` config paths |
| run_game stops with "court"/"gallery missing" | do steps 2 and 3 for that game |
| half 2 much worse than half 1 for every arm | `half2_start` wrong, or IDs swapped between halves in the gallery. Fix, then `--redo production,track` |
| far fewer throws than the match had | the throws export is truncated. Re-run the upstream throw detector |
