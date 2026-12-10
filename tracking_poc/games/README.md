# Game folders for the tracking POC

Each folder is one match. It holds the throw timestamps (`throws.csv`, a cleaned
copy of what the upstream detector produced), a production-style config
(`game.json`), the untouched original in `original/`, and, once you run it,
`cache/` and `out/`.

| folder | match | throws | half-time (`half2_start`) | labels | what's still needed |
|---|---|---|---|---|---|
| `tur_isr` | TUR v ISR 5-4 | 198 | `28:00` **estimated**, check it | none | video, court, home zones |
| `isr_can` | ISR v CAN 5-1 | 209 | `23:00` (from `config/isr_can.json`), check it | none | video, court, home zones |
| `isr_spa` | ISR v SPA 8-3 | **2** | not set | none | video, court, home zones; **the CSV only has 2 throws** |
| `chn_isr_sample` | ISR v CHN, 5-min clip | 20 | single half | 17 carried over | video only |
| `chn_isr_sample_nocrowd` | same clip, crowd noise removed | 20 | single half | 17 carried over | video only |

## 1. Put the video in the folder

Name it `video.mp4`:

```
tracking_poc/games/tur_isr/video.mov
```

The POC scripts also accept any single video file in the folder under any
name. But production's setup scripts read the `video` path in `game.json`,
so `video.mp4` (or editing that line) is the safe choice.

Check what's in place:

```bash
python3 tracking_poc/run_game.py --list
```

## 2. One-off setup per camera: court corners and home zones

The two sample clips skip this: they reuse the full ISR v CHN match's court
and first-half home zones (same broadcast camera). For the other three games,
run both from `goalball-thrower-id/`. Each opens a window:

```bash
cd goalball-thrower-id
python3 scripts/set_court.py --config ../tracking_poc/games/tur_isr/game.json
python3 scripts/build_gallery.py --config ../tracking_poc/games/tur_isr/game.json --half 1
```

- `set_court.py`: click the four corners of the playing surface (about 10 s).
  This is the homography that puts every player in metres.
- `build_gallery.py`: tag the six players in a few frames. This is where each
  player's **home zone** comes from, and the POC names players by those zones,
  so it is the step that matters. Press `h` to tag in the other half too: a
  zone measured in each half beats one mirrored across.
  - The roster in `game.json` is a placeholder: `ISR-A/B/C`, `TUR-A/B/C`, and
    so on. Rename the players there first if you want real names; IDs 1-3 are
    the first team, 4-6 the second.

For `isr_spa` (no half-time set) add `--half 1` to every production command,
or set `half2_start` in its `game.json` first.

## 3. Run the POC

```bash
python3 tracking_poc/run_game.py tur_isr
```

It runs production for a baseline, then detection (the slow step, ~6 s per
throw on the M4 Pro, so ~20 min for a full match), tracking, and the
comparison. Every step is skipped if already done, so it is safe to re-run.
Add `--video` to also render the whole-match tracker video.

Outputs in `games/<game>/out/`:

| file | what |
|---|---|
| `production_rerun.json` | production's answer per throw |
| `poc_predictions_default.json` | every POC arm's answer per throw, with diagnostics |
| `answers_default.csv` | one row per throw: label (if any) and every arm's answer side by side |
| `game_ocsort_0000_end.mp4` | with `--video` |

**Without labels there is no accuracy.** `compare.py` then prints how often
the arms agree with each other, which shows where they differ but not who is
right. To get accuracy, label throws (any number helps; a few dozen gives a
rough figure):

```bash
cd goalball-thrower-id
python3 scripts/label_throwers.py --config ../tracking_poc/games/tur_isr/game.json
```

Then re-run `run_game.py tur_isr`. Only the comparison runs again.

## Things I noticed in the files

- **The two CHI-ISR samples are the first 5 minutes of the ISR v CHN match
  the POC was developed on.** Throw times and release coordinates match it
  exactly. That is why their labels could be carried over (17 of 20; the
  other 3 times don't match a full-match throw). It also means they **are not
  an independent test**. They do test one thing cleanly: whether removing
  crowd noise from the clip changes the result.
- `CHI - ISR sample vid`: a Windows file path was pasted into the team columns,
  and the teams look swapped against the no-crowd version. The path is removed
  in `throws.csv`. The team columns aren't used by either pipeline (team comes
  from the court end), so the swap doesn't matter.
- `ISR CAN 5-1`: from throw 111 the times were written as `25:26:00`. That
  would read as 25 *hours*. They are fixed to `25:26`. The file also has no
  `Start Frame` column, which is fine because only the time is used.
- `TUR_ISR`: the switch of ends happens between throw 105 (24:29) and throw
  107 (28:12). Throw 106 (24:42) already shows ISR in the lower end, 13 s after
  a normal first-half throw, so it may be a false detection during the break.
  `half2_start` is set to `28:00`. Scrub the video around 24:30-28:15 and fix
  it in `game.json` if half-time is elsewhere.
- `ISR CAN`: throws 109-110 (21:35, 21:56) already show switched ends, but the
  long gap (21:56 → 25:26) fits the existing config's `23:00`. Same check
  applies.
- `ISR8_SPA3`: only 2 throws (23:26 and 26:35), with a `Start Frame` that
  implies 50 fps. The export looks truncated. Worth re-running the throw
  detector on that video before reading anything into this game.

`import_games.py` regenerates every folder from the original files
(`--src ~/Downloads`). It overwrites `throws.csv`, `game.json` and the
sample labels, so re-apply any `game.json` edits afterwards.
