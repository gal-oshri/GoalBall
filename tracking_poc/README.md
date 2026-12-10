# Tracking POC — kinematics instead of appearance

A side experiment next to the production pipeline in `../goalball-thrower-id`.
Nothing in that package is modified; this folder only imports its config,
court, CSV, label and gallery loaders.

## The question

Production names the thrower from **where they stand at release**, matched to
hand-tagged home zones. RESULTS.md puts its ceiling at ~80%, because in ~17% of
throws a player throws from a team-mate's spot.

This POC tests the suggestion that follows from that: **track every player
continuously, with motion only (no Re-ID), and carry each identity forward
from a moment where position *is* reliable** — the defensive formation the
team is lying in while the opponent throws, where left wing / centre / right
wing is unambiguous. The thrower is then named by *which track* the
`throwing_player` detection lands on, not by where that track happens to be.

## What is implemented, and where each idea came from

| idea (from the suggestion / literature) | where | notes |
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

## Running it

```bash
python3 tracking_poc/detect_cache.py      # ~30 min on an M4 Pro (MPS), resumable
python3 tracking_poc/track_identify.py    # ~1 min, all arms
python3 tracking_poc/compare.py           # scores vs the 181 labels and production
python3 tracking_poc/render_throw.py throw_2   # mp4 with identities + court minimap
python3 tracking_poc/render_game.py            # whole match, OC-SORT boxes + minimap + HUD
```

Full walkthrough of every stage and algorithm: [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

Other matches: one folder each under `games/`, run with
`python3 tracking_poc/run_game.py <game>`. Setup steps: [games/README.md](games/README.md).

## Results (181 labelled throws, ISR v CHN, both halves)

Production was re-run fresh into `out/production_rerun.json` and reproduces
the documented 72.4% exactly. (The older `predictions_isr_chn.json` in the
package scores 68.5%: it is stale.)

| arm | thrower | team | h1 / h2 | vs production (only-arm-right / only-prod-right, p) |
|---|---|---|---|---|
| production | 72.4% | 99.4% | 74.4 / 70.5 | – |
| POC position at release (prod logic, POC detections) | 60.2% | 97.2% | 77.9 / 44.2 | 13/35, p=0.002 |
| **release Hungarian** (one-to-one lateral match at release, no tracking) | **79.6%** | 97.2% | 77.9 / 81.1 | 19/6, p=0.015 |
| custom slot tracker | 70.7% | 98.3% | 75.6 / 66.3 | 29/32, p=0.80 |
| **OC-SORT, no Re-ID** + anchor naming | **80.7%** | 97.2% | 86.0 / 75.8 | 33/18, p=0.049 |
| ByteTrack, no Re-ID + anchor naming | 80.7% | 97.2% | 86.0 / 75.8 | 31/16, p=0.040 |
| vote: prod + slot + OC-SORT + ByteTrack | **85.6%** | 99.4% | 87.2 / 84.2 | 26/2, p<0.001 |
| vote: prod + release Hungarian + OC-SORT | 81.2% | 99.4% | | 18/2, p<0.001 |

### What it means

1. **The ~80% "ceiling" in RESULTS.md was not a ceiling.** It assumed each
   throw is named on its own against the zones. Two ways past it work:
   matching the attacking team's three players to the three zones *jointly*
   (one-to-one), and tracking identity back from the defensive formation.
2. **Most of the gain comes from the one-to-one topology constraint, not from
   tracking.** Release Hungarian (no tracking) and OC-SORT score the same
   (16/14 discordant, p=0.86). But they are wrong on *different* throws (30
   discordant), which is why voting them together helps. On the longest tracks
   (≥10 s carried) OC-SORT names 78% correctly against 51% for release
   position, so carrying identity is real. It is just not stronger than the
   topology prior on its own.
3. **The custom slot tracker lost to off-the-shelf OC-SORT/ByteTrack.** On
   detector-located throws it is good (77.0% vs production's 72.7%), but its
   motion-only fallback is broken (20% on the 20 fallback throws). It also
   anchors every identity at the window start, so one swap anywhere in ~10 s
   is fatal. Boxmot arms name from the thrower track's own first second, which
   is more forgiving.
4. **Pose detector resolution mattered more than any tracker setting.** The
   goalball detector almost never fires on non-throwers (≈0.1 boxes/frame at
   conf ≥ 0.25), so tracking rides on YOLOv8-pose. 960 px lifts far-end recall
   from 2.2 to 2.9 of 3 players.
5. **Half 2 is still the weak half for position-only arms** (44% for raw
   position). Joint matching fixes most of that (81%).

### Caveats

- One match, 181 throws. The fixed-threshold arms and the 4-way vote were
  written before the full results were seen, but nothing has been validated
  on a second match. The goalball detector's training set is also unknown
  (see RESULTS.md).
- The OC-SORT and ByteTrack rows match because both trackers produce nearly
  the same tracks here (161/181 identical answers), not because of a bug in
  shared code. The naming step is shared on purpose.
- Differences of a few throws are noise. Only the p<0.05 rows are claims.

### Worth doing next

- Port **release Hungarian** into production. It is ~20 lines, needs no new
  models, and gives +7 points on its own.
- Give OC-SORT naming a proper fallback for throws where the detector finds
  no thrower, then evaluate the vote on a second match (ISR v CAN config
  exists).
