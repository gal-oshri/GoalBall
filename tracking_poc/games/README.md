# Match folders

Each match the POC runs on is one folder here, created by `new_game.py`. The
steps that fill it in are in [../RUNNING.md](../RUNNING.md).

```
games/<game>/
  original/        the throws file as received                    new_game.py
  throws.csv       cleaned copy the pipeline reads                new_game.py
  game.json        production-format config                       new_game.py, edit by hand
  video.*          the match video                                you
  court.json       court corners -> homography                    set_court.py
  gallery/         tagged players, home zones per half            build_gallery.py
  labels.csv       who really threw each ball                     label_throwers.py
  cache/           detections (large, regenerable)                detect_cache.py, render_game.py
  out/             production's and every arm's answers, videos   run_game.py, render_game.py
```

## Creating one

```bash
python3 tracking_poc/games/new_game.py <game> --throws <file.csv|.xlsx> --teams <TEAM1> <TEAM2> --half2 MM:SS
```

- `<game>`: a short folder name, e.g. `isr_can`.
- `--teams`: the two teams. The roster becomes `<TEAM1>-A/B/C` (ids 1-3) and
  `<TEAM2>-A/B/C` (ids 4-6).
- `--half2`: when the teams change ends. Leave it out for a clip with one half.
- `--title`: the match name shown in output (default `TEAM1 vs TEAM2`).

The throws file needs a `Start Time (mm:ss)` column. Two common export
problems are fixed on the way in: times written as `25:26:00` become `25:26`,
and a file path pasted into the team columns is removed. The untouched file
is kept in `original/`.

## `game.json`

Paths are relative to `goalball-thrower-id/`, because production's tools
read the same file. The fields you may need to change:

| field | meaning |
|---|---|
| `video` | the video file. Must match its name in the folder (`video.mp4` by default) |
| `half2_start` | `"MM:SS"` when the teams change ends; `null` = one half |
| `roster` | player names and teams by id; rename A/B/C to real names if you like |
| `gallery_dir`, `court_file` | point at another match's files to reuse them (same camera) |
