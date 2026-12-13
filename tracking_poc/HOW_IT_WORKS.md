# The tracking POC, end to end

This document explains `tracking_poc/`: what problem it attacks, every stage
of the pipeline, every algorithm it uses and why, how the answers are scored,
and how to read its output and videos. It
assumes you know the production pipeline only roughly. Section 1 recaps it.
The commands to run it on a match, step by step, are in [RUNNING.md](RUNNING.md).

---

## 0. One-paragraph summary

Production names the thrower by **where** the `throwing_player` box is at
release, compared with each player's usual throwing spot ("home zone").
That fails whenever a player throws from a team-mate's spot. The POC adds
three things. It **tracks every player with motion only**: OC-SORT /
ByteTrack, with no appearance model, because the players look identical. It
works **on the court floor in metres**, using the homography. And it names
players **jointly**: a team always has exactly three players and they cannot
share a zone, so the three are matched to the three zones together, one to
one (Hungarian algorithm), instead of each throw being judged alone. Each of
these is an "arm" that names the thrower on its own; votes combine them with
production, and every arm is scored against hand labels and against
production on the same throws.

---

## 1. The problem: why nearest-zone naming fails

Goalball facts that shape everything:

- 3 players per team on court, **identical kit, blacked-out eyeshades**. You
  cannot tell team-mates apart by how they look. Teams can be told apart
  only by which end of the court they are in.
- Each team defends its own end and throws from it. They **swap ends at
  half-time** (`half2_start` in the match config).
- A player usually throws from roughly the same place: left wing, centre or
  right wing. Those spots are the **home zones**, hand-measured per half
  in the gallery manifest (`home_zones_by_half`).
- When defending, the three players lie along their goal line in a fixed
  left / centre / right order. **That formation is the most reliable moment
  to know who is who.**

Production (`goalball-thrower-id/`) per throw:

1. Run the goalball detector (`Model Weights/best.pt`) around the release.
   Its class 0 `throwing_player` box finds the thrower.
2. Project the box's feet to the court and pick the **nearest home zone**.
   That zone's player is the answer.
3. An OSNet appearance embedding (with an LDA projection) is a weak
   tie-break. Motion and posture are the fallback when nothing is detected.

The team is nearly always right, because the court end gives it away. The
hard part is *which of the three*. Whenever a player throws from a team-mate's
spot (a wing runs across, or the centre throws from a wing), nearest-zone
is wrong by construction. Appearance cannot rescue it, because everyone looks the same.

---

## 2. The idea the POC tests

The POC applies four ideas from the multi-object tracking literature:

| idea | what it became |
|---|---|
| Kinematics over appearance (ByteTrack, OC-SORT, no Re-ID) | boxmot OC-SORT and ByteTrack with Re-ID off, plus a custom tracker that borrows both trackers' key mechanisms |
| Exploit the static camera | (a) homography: everything in court metres; (b) court topology: zones *are* identity; (c) MOG2 background subtraction to verify weak boxes |
| Keypoints over boxes | YOLOv8-pose ankles give the floor point of a standing player; head points are stored |
| Explicit occlusion handling ("merged" class, slots) | exactly-3-slots-per-team tracker; a player hidden behind a team-mate is held inside that team-mate's cluster with frozen identity |

The core bet, stated simply:

> Don't ask "whose spot is the ball thrown from?" Ask "**which player is
> this**, given where each player was a few seconds ago, when everyone was
> still in their defensive spot?" Then carry that identity forward with
> motion alone.

---

## 3. Files and the flow

```
detect_cache.py   stage 1  video -> detections per throw window (cached)
track_identify.py stage 2  detections -> tracks -> a named thrower, per arm
compare.py        stage 3  every arm vs the labels and vs production, plus votes
run_game.py       driver   runs production + stages 1-3 for one match folder
render_throw.py   debug    one throw, custom slot tracker, with minimap
render_game.py    debug    the WHOLE match, OC-SORT boxes, with minimap + HUD
common.py         shared   loads config/court/throws/labels/roster/zones from production
```

```
 video ──► [1 detect_cache] ──► cache/dets/throw_N.pkl
                                        │
                                        ▼
                               [2 track_identify]
              fuse ─► per-frame candidates (box, conf, floor point in m, side)
                │
     ┌──────────┼──────────────┬───────────────┬────────────────┐
     ▼          ▼              ▼               ▼                ▼
 position  release_hungarian  slot tracker   OC-SORT        ByteTrack
     │          │              │               │                │
     └──────────┴──────► out/poc_predictions_<tag>.json ◄───────┘
                                        │
                                        ▼
                               [3 compare]  ── accuracy, McNemar vs production, votes
```

Nothing in `goalball-thrower-id/` is changed. `common.py` adds that package
to `sys.path` and reuses its loaders, so the court calibration, throw CSV,
labels and zones are exactly the ones production uses.

### 3.1 One folder per match, and `run_game.py`

Every match lives in `games/<game>/`, and every stage takes `--game <game>`:

```
games/<game>/
  original/        the throws file as received          (new_game.py)
  throws.csv       cleaned throw times                   (new_game.py)      
  game.json        production-format config: paths, half2_start, roster
  video.mov        the match video                       (you)
  court.json       4 court corners -> homography         (set_court.py, by hand)
  gallery/         tagged players -> home zones per half (build_gallery.py, by hand)
  labels.csv       who really threw                      (label_throwers.py, by hand)
  cache/dets/      stage-1 detections per throw          (detect_cache.py)
  out/production_rerun.json       production's answers   (predict_throwers.py)
  out/poc_predictions_default.json every arm's answers   (track_identify.py)
  out/answers_default.csv         one row per throw, label + every arm (compare.py)
```

`common.load_game(name)` is the single entry point. It reads `game.json`
with production's config loader, so relative paths resolve against
`goalball-thrower-id/` exactly as production's own scripts resolve them. It then loads the court,
throws, labels, roster and the per-half home zones from the gallery manifest.
It stops with setup instructions if the video, court or gallery is missing.
With no `half2_start` the whole match is one half.

`run_game.py <game>` chains it all: check, production baseline, detect,
track, compare. It skips every step whose output exists. Labelling and the
two hand-setup steps stay manual, because they are the ground truth. The
commands, in order: [RUNNING.md](RUNNING.md).

---

## 4. Stage 1: detection (`detect_cache.py`)

### 4.1 Which frames: the tracking window

For each throw, a window of video is processed:

- **Start**: when the throwing team was last *defending*. That is the
  previous throw's start (normally the opponent's throw), capped at 12 s
  back, and at least 3 s back. At that moment the team is lying in
  formation, with left / centre / right reliable.
- **End**: start of the throw + 60% of the throw's length. That covers the
  release.
- A window never crosses half-time, because ends and zones change.
- Sampling: every 3rd frame, about 10 fps. Players move slowly enough that
  this loses nothing and saves 3× compute.

### 4.2 The two detectors

**Goalball detector** (`best.pt`, YOLOv8, trained on goalball):
- class 0 `throwing_player`, class 1 `defending_player`. COCO classes are
  dropped.
- Run at **conf 0.05**, very low on purpose (see ByteTrack below: low-score
  boxes are useful to a tracker even though they are useless alone).
- It is trained to find the *thrower*, and rarely boxes players who are
  not throwing. So it cannot drive tracking alone.

**Pose model** (`yolov8m-pose.pt`, COCO person + 17 keypoints):
- Finds every person, standing or lying, plus keypoints (nose, eyes, ears,
  shoulders … ankles).
- Run at **960 px input** instead of the default 640, because far-end
  players are small and are often missed at 640 (`--pose-imgsz`).

### 4.3 Background subtraction (MOG2)

The camera does not move, so a background model separates moving or present
people from the static floor, nets and crowd:

- OpenCV `createBackgroundSubtractorMOG2`, on a 640×360 copy of every frame
  (not just sampled ones), warmed up for 2 s before the window.
- For each detected box we store `fg` = the fraction of its pixels the
  background model calls foreground.
- Later a weak box with a high `fg` gets a small confidence boost
  (`eff = conf + 0.15·fg`). This is cheap verification that "something is
  really there". It helps players lying still whose detector score is low.

### 4.4 What is cached

`cache/dets/throw_N.pkl` holds, per sampled frame: goalball boxes, confs,
classes and fg ratios; pose boxes, confs, 17 keypoints and fg ratios.
Detection is the slow stage (about 6 s per throw on an M4 Pro, MPS). After it, every tracking run takes about a minute.

---

## 5. Stage 2a: turning detections into court positions (`fuse`)

Each frame's raw boxes become one clean list of candidates:

1. **Merge the two detectors.** Goalball boxes come first, because the
   detector knows what a goalball player lying on the floor looks like.
   A pose box overlapping one by IoU > 0.4 just donates its keypoints. A
   pose box with no goalball match is added as a new candidate, with conf ×
   0.9. Duplicates (IoU > 0.6) are merged, keeping the higher thrower score.
2. **Find the floor point**, the spot on the floor under the player.
   - Standing (box taller than wide): the mean of the **ankle keypoints**
     where visible. This is the keypoint idea: ankles are much more
     accurate than the box bottom when legs are spread or the box is cut by
     the net.
   - Lying (box wider than tall): the body is on the floor, so use a point
     35% of the box height above its bottom edge.
3. **Homography to metres.** `court.to_plane` maps image coordinates to the
   court plane (0..1), scaled to **9 m wide × 18 m long**. From here on,
   everything is in metres on a flat court. Distances mean the same at the
   near and far end, which pixel distances do not.
4. **Gate.** Points outside the court (x ∉ [−0.3, 9.3] m, y ∉ [−1, 19] m)
   are dropped: referees, bench, crowd.
5. **Side.** y < 9 m is the "top" (far) end, otherwise "bottom". Combined
   with `team_ends` (computed from the half's zones), that gives the team.

Each candidate is `{box, pos (m), conf, eff, thrower score, flat, head, side}`.

---

## 6. Stage 2b: the five arms

An **arm** is one complete way of producing an answer. All arms use the
*same* fused detections, so any difference between them comes from the
method, not from detection.

### 6.1 `position`: production's logic, re-run

The thrower detections at release (thrower score ≥ 0.15) each vote for the
nearest home zone, weighted by score. This reproduces production's core idea
on POC detections, as a like-for-like baseline. It is not identical to
production, which has extra machinery (Re-ID tie-break, fallbacks, its own
detection settings). It isolates the effect of the naming method on the same
detections.

### 6.2 `release_hungarian`: joint matching, no tracking

At each release frame, take the three strongest candidates on the thrower's
side (always including the thrower box). Match them **one-to-one** to that
team's three home zones with the **Hungarian algorithm**
(`scipy.optimize.linear_sum_assignment`). The thrower is whichever player
the thrower box got.

- Cost = **lateral distance** |Δx| + 0.25·|Δy|. Left / centre / right is
  what defines a role. Depth varies a lot (step-in, run-up), so it is
  down-weighted.
- Why it can do better than nearest-zone: if the right wing steps toward the centre, the
  nearest zone says "centre". But the centre player is *also* on court,
  standing in the centre. One-to-one matching forces the three boxes into
  three different zones, so the stepping wing still ends up "right wing" as
  long as the lateral order holds.
- It is also an **ablation**: comparing it with the tracking arms shows how
  much comes from tracking and how much from the one-player-per-zone
  constraint alone.

### 6.3 `slot`: custom roster-constrained tracker in metres

A tracker designed specifically for goalball. It combines several
techniques:

**Slots, not tracks.** Each team gets *exactly three* slots, created once and
never spawned or deleted. A normal multi-object tracker creates a new ID
whenever it loses someone. Here the roster is known, so every detection must
be one of the three. A team's slots only see detections in its own end: the
centre line is a wall.

**Initialisation.** When a side first shows 3 confident detections (or ≥ 1
after 1.5 s), they are matched to the zones by Hungarian to give each slot a
starting point.

**Motion model.** Each slot holds position and velocity in m/s:
- `predict`: position += velocity·dt. While a slot has no detection,
  velocity decays (×0.3 per step) so a lost slot stops instead of sliding
  across the court.
- `update` (normal): smoothed position (70% new observation) and velocity.
  Speed capped at 7 m/s.
- `update` after a gap: the **OC-SORT observation-centric re-update**. A
  plain Kalman filter that coasted for a while has a wrong velocity. OC-SORT
  instead recomputes the velocity from the **two real observations** either
  side of the gap. This is the key idea of OC-SORT (Cao et al., CVPR 2023).

**Association (ByteTrack two-stage + joint assignment).**
1. Split candidates into **high** (eff ≥ 0.35) and **low** (0.12–0.35).
2. Match slots to high boxes first, then any slot still unmatched to low
   boxes. This is ByteTrack's idea (Zhang et al., ECCV 2022): low-score
   boxes are often real but occluded people. Throwing them away loses
   tracks; using them only for leftovers avoids false matches.
3. With at most 3 slots, the assignment is brute-forced exactly (every
   combination). Costs:
   - distance in metres;
   - an unmatched slot pays its **gate**: 1.5 m, growing slowly while it is
     missing, capped at 2.1 m;
   - a small **order penalty** (0.4) for each pair of slots whose
     left / right order would flip. Players *can* cross, so this is a
     tie-break, not a rule.

**Occlusion clusters (the "merged players" idea).** When two team-mates
overlap, the detector often returns one box for both. A normal tracker would
give that box to one slot, and the other would coast and drift. Here, an
unmatched slot within 1 m of a team-mate's matched box is marked
**"cluster"**: it is held inside that cluster, its identity is frozen, and
its position is pulled gently toward the cluster. When the players separate,
the order prior decides who is who. This emulates the "merged class" from
the suggestion at the tracker level, because training a real merged class
needs labelled data the repo does not have.

**Anchoring identity.** After the whole window is tracked, identity is
decided **offline** (the GTA-style "global association" idea: decide with
the whole window in view, not frame by frame):
- Find **clean frames** in the first ~4 s: all three slots observed and
  each pair > 1.2 m apart laterally. That is the defensive formation.
- Take each slot's median position over those frames. Match the slots to the
  zones by Hungarian on the lateral cost. Each slot now has a player name.

**Answer.** The thrower detections at release vote, by score, for the slot
that observed them (or the nearest slot within 1.5 m). That slot's name is
the answer. With no thrower detection, it falls back to the slot that moved
most and was upright. This fallback is crude.

### 6.4 `ocsort` and `bytetrack`: off-the-shelf trackers (boxmot)

The library implementations, run in **image space** on the same fused boxes,
with appearance/Re-ID disabled:

- **OC-SORT**: Kalman filter with an observation-centric re-update (above),
  observation-centric momentum (direction consistency in the matching cost,
  `inertia=0.2`), and a ByteTrack-style second stage (`use_byte=True`).
  `max_age=60` frames, about 6 s at 10 fps: a lost track survives that long
  and can be recovered. `iou_threshold=0.2` is loose, because lying players
  move little but boxes jitter.
- **ByteTrack**: Kalman filter + IoU matching in two stages (high then
  low). `track_buffer=60`.

These trackers *do* create new IDs when they lose someone, so naming needs
its own step:

1. The thrower detections at release vote for a **track ID**.
2. Follow that track **back to its first second** of life, which is usually
   early in the window, while the team was still in formation.
3. Take the mean floor positions, during that second, of the tracks on that
   side. Keep the three longest-lived (always including the thrower's).
4. Hungarian-match them to the three zones. The thrower track's zone is the
   answer.

This is more forgiving than the slot tracker. Identity is read from the
thrower track's *own* early life, so a swap elsewhere in the window doesn't
matter.

### 6.5 Votes (in `compare.py`)

Each arm names one player per throw. A vote counts those names.

- **4-way: prod + slot + OC-SORT + ByteTrack.** The name given most often
  wins (4-0 or 3-1). On a tie (2-2, or all different), production's answer
  wins if it is among the tied names. An arm with no answer for a throw
  doesn't vote.
- **3-way: prod + release_hungarian + OC-SORT.** The first name that two
  voters agree on wins. If all three differ, production's answer stands.

Voting helps only when the voters make **different** mistakes. The arms are
built to fail differently:

- Production fails when a player throws from a team-mate's spot.
- The trackers fail when two team-mates cross and their boxes swap.
- Release Hungarian fails when the joint assignment is pulled by one badly placed player.

When only one of them is fooled on a throw, the others outvote it.

The 4-way has a weakness in its ballots. OC-SORT and ByteTrack agree on most
throws, so they act close to one voter with a double vote. The 3-way uses
more independent arms.

---

## 7. Stage 3: scoring (`compare.py`)

- Ground truth: the match's `labels.csv` (`thrower_player_id`), written by
  `label_throwers.py`. Throws marked unsure are left out.
- Production's answers: run fresh by `run_game.py` into
  `out/production_rerun.json`.
- Per arm: thrower accuracy, team accuracy, half 1 and half 2 accuracy.
- **Paired significance: exact McNemar test.** Comparing two methods on the
  *same* throws, only the throws where they disagree carry information:
  b = arm right / production wrong, c = the reverse. Under "no difference",
  b ~ Binomial(b + c, ½). The two-sided exact p-value is computed from that.
  This is the right test for paired classifiers. Comparing two accuracies
  as if independent would overstate certainty.

---

## 8. Reading the output

`compare.py` (the last step of `run_game.py`) prints:

1. **One row per arm and vote**: correct / labelled throws, thrower
   accuracy, team accuracy, half 1 and half 2 accuracy.
2. **Paired vs production**: for each arm, *b / c / p*. b = throws only the
   arm got right, c = throws only production got right, p = exact McNemar.
   Treat p ≥ 0.05 as "no shown difference"; a few throws either way is noise.
3. **Detector-located vs fallback** throws, for production, position and
   slot. These show whether an arm's errors come from throws the detector
   did not find.

With no labels it prints instead how often each pair of arms gives the same
answer. That shows where they differ, not who is right.

Always written: `out/answers_default.csv`, one row per throw: start time,
half, label (if any) and every arm's answer. Use it to find and watch the misses.

Things to keep in mind when reading a match's numbers:

- OC-SORT and ByteTrack often give the same answers. On 3-vs-3 with slow
  players the two trackers behave almost identically; that's not a bug.
- If `best.pt` was trained on frames of the match being scored, every
  detector-based number, production's included, is optimistic.
- Half 2 much worse than half 1 for every arm usually means a wrong
  `half2_start`, or player IDs swapped between halves in the gallery.

---

## 9. Seeing it: the videos

### Whole match: `render_game.py`

```bash
python3 tracking_poc/render_game.py --game <game>                       # whole match
python3 tracking_poc/render_game.py --game <game> --start 21:30 --end 23:00   # any range
python3 tracking_poc/render_game.py --game <game> --tracker bytetrack --show-raw --scale 0.75
```

Output: `games/<game>/out/game_<tracker>_<start>_<end>.mp4`, at real-time speed (10 fps
from every 3rd frame). Detections are cached per minute in
`games/<game>/cache/game/s3_p960/`, so a second render, or a different range or tracker,
skips detection.

How to read it:
- **Box colour + `#id`**: the OC-SORT track ID. If a player's colour or number
  changes, the tracker lost them and started a new track: an ID switch.
- **Dashed box**: the tracker is keeping the track alive with *no* detection
  this frame, coasting through an occlusion on its prediction.
- **Thick red box + `THROWER 0.94`**: the goalball detector's
  `throwing_player` class fired, with its score.
- **`AAA ~AAA-B`**: the team comes from the court end. `~AAA-B` is a **live
  topological guess**: that end's three tracks matched one-to-one to the
  zones *in this frame* (release Hungarian, applied every frame). It is
  deliberately *not* a tracked identity. Watch it flip when players cross:
  that is exactly the failure that carrying identity is meant to fix.
- **Minimap**: floor points in metres. Filled dot = detected this frame,
  hollow = coasting, red ring = thrower. Crosses = the half's home zones
  (A / B / C). Defenders sit on their goal line, behind the crosses. The
  crosses are *throwing* spots, measured further forward.
- **HUD** (top left): clock, half, number of tracks. During a throw: throw
  ID, the label, production's answer, and the POC's OC-SORT and release
  Hungarian answers. You can see, throw by throw, who got it right.
- `--show-raw` also draws, in grey, candidate boxes the tracker did not use.

Note: this whole-game run uses one OC-SORT per half, across all throws.
The scored POC instead restarts the tracker for each throw's window. The
video shows the tracker's behaviour; the scores come from `track_identify.py`.

### One throw, custom tracker: `render_throw.py`

```bash
python3 tracking_poc/render_throw.py throw_2 --game <game>
```

Draws the **slot tracker**, with boxes coloured by the *named* player (after
anchoring) and the same minimap. Good for seeing why the slot tracker got
a throw right or wrong, for example when a wing crosses to throw from in
front of team-mates.

---

## 10. Glossary

| term | meaning |
|---|---|
| **homography** | a 3×3 projective map from image pixels to the flat court plane, from 4+ known court points (`court.json`) |
| **floor point** | the spot on the floor under a player: ankles if standing, lower body if lying |
| **home zone** | a player's usual throwing spot, measured per half |
| **Hungarian algorithm** | finds the cheapest one-to-one matching between two sets (here 3 players ↔ 3 zones) |
| **Kalman filter** | predicts a moving object's next position from its velocity, then corrects with the measurement |
| **ByteTrack** | tracker that also associates low-confidence boxes, but only to tracks left unmatched by high-confidence ones |
| **OC-SORT** | SORT variant that re-estimates motion from real observations after an occlusion, instead of trusting the drifted prediction |
| **Re-ID** | appearance embedding to recognise a person again. Turned off here, because team-mates look identical |
| **IoU** | intersection-over-union of two boxes, 0..1 |
| **MOG2** | Gaussian-mixture background model: per pixel, "is this the usual background?" |
| **ID switch** | a tracker swaps two people's identities, or gives one person a new ID |
| **arm** | one complete method producing an answer per throw |
| **McNemar test** | paired significance test using only the cases where two methods disagree |

## 11. References

- OC-SORT: Cao et al., *Observation-Centric SORT*, CVPR 2023
- ByteTrack: Zhang et al., ECCV 2022
- SportsMOT benchmark: Cui et al., ICCV 2023 — https://openaccess.thecvf.com/content/ICCV2023/papers/Cui_SportsMOT_A_Large_Multi-Object_Tracking_Dataset_in_Multiple_Sports_Scenes_ICCV_2023_paper.pdf
- Deep-EIoU (sports MOT with expansion IoU): https://ar5iv.labs.arxiv.org/html/2306.13074
- MeMoSORT (motion-memory SORT, 82.1 HOTA SportsMOT): https://arxiv.org/html/2508.09796v1
- GTA, global tracklet association: https://arxiv.org/pdf/2411.08216
- SportMamba: https://arxiv.org/html/2506.03335v1
- Selective Mask Propagation: https://arxiv.org/pdf/2606.13033
- boxmot (the OC-SORT / ByteTrack implementations used): https://github.com/mikel-brostrom/boxmot
