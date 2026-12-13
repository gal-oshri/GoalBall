# Tracking POC — kinematics instead of appearance

A second way to name the goalball thrower, next to the production pipeline in
`../goalball-thrower-id`. Nothing in that package is modified; this folder
only imports its config, court, CSV, label and gallery loaders, and runs
production as the baseline it is compared with.

## The question

Production names the thrower from **where they stand at release**, matched to
hand-tagged home zones. That is wrong by construction whenever a player
throws from a team-mate's spot.

This POC tests the alternative: **track every player
continuously, with motion only (no Re-ID), and carry each identity forward
from a moment where position *is* reliable** — the defensive formation the
team is lying in while the opponent throws, where left wing / centre / right
wing is unambiguous. The thrower is then named by *which track* the
`throwing_player` detection lands on, not by where that track happens to be.

## What is implemented

| idea (from the tracking literature) | where | notes |
|---|---|---|
| ByteTrack two-stage association (low-score boxes kept) | `track_identify.py` `run_slot_tracker`, and the boxmot `bytetrack` arm | weak boxes only fill slots still unmatched |
| OC-SORT observation-centric re-update, no Re-ID | slot tracker `Slot.update`, and the boxmot `ocsort` arm | velocity after a gap comes from real observations |
| Court homography, tracking in metres | `common.to_metres` | floor point = ankles (pose) when standing, body centre when lying |
| Court topology as identity | `run_slot_tracker` re-anchor | Hungarian on *lateral* distance to home zones, from clean 3-player defensive frames only |
| Known roster as a hard constraint | slot tracker | exactly 3 slots per team, never spawned; the centre line is a wall |
| Background subtraction (MOG2) | `detect_cache.py` | foreground ratio boosts weak boxes (static camera) |
| Keypoints over boxes | `detect_cache.py`, `fuse` | YOLOv8-pose ankles anchor the floor point; head point stored |
| Occluder–occludee clusters | slot tracker | an unmatched slot inside a team-mate's box is held in the cluster with frozen identity; a left/centre/right ordering prior resolves the split |
| Global/offline association (GTA-style) | identity is assigned after the whole window is tracked | |

**Not done, and why:** a fine-tuned "merged players" class and a head-keypoint
detector both need labelled goalball training data that is not in the repo;
the cluster logic above emulates the merged class at the tracker level instead.

It also has **release Hungarian**: no tracking, the attacking team's three
players matched one-to-one to their three home zones at release. And it has
**votes** that combine production with the arms. Every arm and vote is scored
against hand labels and against production on the same throws.

## Running it

Every match gets its own folder under `games/`. The full step-by-step, from
the throws file to the accuracy table, is in **[RUNNING.md](RUNNING.md)**.
In short:

```
python3 tracking_poc/games/new_game.py <game> --throws <file> --teams A B --half2 MM:SS
put the match video in tracking_poc/games/<game>/
set_court.py, build_gallery.py           (from goalball-thrower-id/, by hand, once per match)
python3 tracking_poc/run_game.py <game>  production + detect + track + compare
label_throwers.py                        (from goalball-thrower-id/, by hand)
python3 tracking_poc/run_game.py <game>  again: accuracy per arm, McNemar vs production
python3 tracking_poc/render_game.py --game <game>   optional: whole-match tracker video
```

How every stage and algorithm works: **[HOW_IT_WORKS.md](HOW_IT_WORKS.md)**.

## Files

| file | what |
|---|---|
| `run_game.py` | runs everything for one match; skips steps already done |
| `detect_cache.py` | stage 1: goalball detector + YOLOv8-pose + MOG2 on each throw's window, cached |
| `track_identify.py` | stage 2: fuse detections, run the five arms, write each arm's answer |
| `compare.py` | stage 3: votes, accuracy, McNemar vs production, per-throw CSV |
| `common.py` | loads a match through production's loaders |
| `render_game.py` | whole-match video: tracker boxes, court minimap, HUD |
| `render_throw.py` | one throw through the slot tracker |
| `games/new_game.py` | creates a match folder from a throws file |

## Requirements

The production package's requirements, plus `boxmot` (OC-SORT / ByteTrack),
`scipy` and `pandas` (+ `openpyxl` for `.xlsx` throws files).
