"""
Stage 2 - track every player through the window, then name the thrower.

Pure kinematics: no appearance, no Re-ID. Identity comes from the court.

ARMS (all on the same cached detections, so differences are the tracker)

  position   the thrower detection's floor point at release -> nearest home
             zone. This is the production pipeline's logic, re-run here so the
             tracking arms can be compared against it like-for-like.

  slot       custom roster-constrained tracker in COURT METRES:
               * homography: every detection's floor point (ankles when the
                 pose model sees them) is projected to the 9 x 18 m court
               * exactly 3 slots per team, never more, never spawned - the
                 roster is known, so a detection can only ever be one of them
               * the centre line is a hard wall: a team's slots only see
                 detections in that team's end
               * OC-SORT ideas on a constant-velocity filter: observation-
                 centric re-update after a gap, velocity decay while coasting
               * ByteTrack two-stage association: confident boxes first, then
                 weak boxes (boosted by the MOG2 foreground ratio) for the
                 slots still unmatched
               * occluder-occludee clusters: when two team-mates collapse into
                 one box the unmatched slot is held INSIDE that cluster with
                 frozen identity instead of being re-assigned, and the joint
                 assignment carries a small left/centre/right ordering prior
                 so the split resolves topologically
               * identity is fixed at the ANCHOR: the slots' mean positions
                 while the team is still in defensive formation, matched
                 one-to-one (Hungarian) to the measured home zones
             The thrower detection at release is mapped to a slot, and the
             slot carries the name it was given at the anchor.

  ocsort / bytetrack
             the off-the-shelf boxmot trackers in image space (appearance
             off). The thrower's track is followed back to its first second,
             and the tracks on that side at that moment are matched
             one-to-one to the home zones.

    python3 tracking_poc/track_identify.py --game <game>
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import pickle

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import add_game_arg, COURT_L_M, half_of, load_game, team_ends, to_metres, zones_metres

HEAD_KP = [0, 1, 2, 3, 4]
ANKLE_KP = [15, 16]


# ---------------------------------------------------------------- detections
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def fuse(rec, game, args):
    """
    One candidate list per frame: goalball detector boxes first (they know
    what a goalball player lying on the floor looks like), pose-only boxes
    added where the detector has nothing. Keypoints are attached by IoU.
    """
    W, H = game["width"], game["height"]
    court = game["court"]
    cands = []
    for b, c, k, fg in zip(rec["gb_boxes"], rec["gb_conf"], rec["gb_cls"], rec["gb_fg"]):
        cands.append(dict(box=b, conf=float(c), thrower=float(c) if k == 0 else 0.0,
                          fg=float(fg), kp=None, src="gb"))
    for b, c, kp, fg in zip(rec["pose_boxes"], rec["pose_conf"], rec["pose_kpts"], rec["pose_fg"]):
        best, bi = 0.0, -1
        for i, cd in enumerate(cands):
            if cd["src"] != "gb":
                continue
            o = iou(b, cd["box"])
            if o > best:
                best, bi = o, i
        if best > 0.4:
            if cands[bi]["kp"] is None:
                cands[bi]["kp"] = kp
            continue
        cands.append(dict(box=b, conf=float(c) * 0.9, thrower=0.0, fg=float(fg),
                          kp=kp, src="pose"))
    # merge duplicate goalball boxes (a player can be both classes)
    cands.sort(key=lambda d: -max(d["conf"], d["thrower"]))
    kept = []
    for cd in cands:
        dup = next((k for k in kept if iou(k["box"], cd["box"]) > 0.6), None)
        if dup is not None:
            dup["thrower"] = max(dup["thrower"], cd["thrower"])
            if dup["kp"] is None:
                dup["kp"] = cd["kp"]
            continue
        kept.append(cd)

    out = []
    for cd in kept:
        x1, y1, x2, y2 = cd["box"]
        w, h = x2 - x1, y2 - y1
        flat = w / max(1.0, h)
        fx, fy = (x1 + x2) / 2, y2
        kp = cd["kp"]
        if kp is not None:
            ank = kp[ANKLE_KP]
            ok = ank[:, 2] > 0.35
            if ok.any() and flat < 1.0:
                fx, fy = float(ank[ok, 0].mean()), float(ank[ok, 1].mean()) + 0.03 * h
        if flat >= 1.0:          # lying down: the body is on the floor
            fy = y2 - 0.35 * h
        p = to_metres(court, fx / W, fy / H)
        if not (-0.3 <= p[0] <= 9.3 and -1.0 <= p[1] <= COURT_L_M + 1.0):
            continue
        head = None
        if kp is not None:
            hk = kp[HEAD_KP]
            ok = hk[:, 2] > 0.35
            if ok.any():
                head = (float(hk[ok, 0].mean()), float(hk[ok, 1].mean()))
        eff = cd["conf"] + args.fg_boost * cd["fg"]
        out.append(dict(box=cd["box"], pos=p, conf=cd["conf"], eff=eff,
                        thrower=cd["thrower"], flat=flat, head=head,
                        side="top" if p[1] < COURT_L_M / 2 else "bottom"))
    return out


# ---------------------------------------------------------------- slot tracker
class Slot:
    def __init__(self, pos):
        self.pos = np.array(pos, float)
        self.vel = np.zeros(2)
        self.last_obs = self.pos.copy()
        self.missed = 0
        self.hist = []          # (frame, pos, det or None, state)

    def predict(self, dt, decay):
        self.pos = self.pos + self.vel * dt
        if self.missed:
            self.vel *= decay

    def update(self, p, dt, max_speed):
        p = np.asarray(p, float)
        if self.missed:
            # OC-SORT observation-centric re-update: the velocity over the gap
            # comes from the two real observations, not the drifted prediction
            v = (p - self.last_obs) / ((self.missed + 1) * dt)
            self.vel = 0.5 * v
            self.pos = p
        else:
            v = (p - self.pos) / dt + self.vel
            self.vel = 0.6 * self.vel + 0.4 * v
            self.pos = 0.3 * self.pos + 0.7 * p
        sp = np.linalg.norm(self.vel)
        if sp > max_speed:
            self.vel *= max_speed / sp
        self.last_obs = p.copy()
        self.missed = 0


def assign_team(slots, dets, gate_base, gate_grow, order_w):
    """
    Joint assignment of <=3 slots to detections, brute force (tiny problem).
    Cost = distance in metres; an unmatched slot pays its gate. A small
    penalty for each pair whose left-right order flips relative to the
    prediction - a tie-break, not a rule (players do cross).
    """
    n = len(slots)
    gates = [min(gate_base + gate_grow * s.missed, gate_base * 1.4) for s in slots]
    options = [None] + list(range(len(dets)))
    best, best_cost = None, math.inf
    for combo in itertools.product(options, repeat=n):
        used = [c for c in combo if c is not None]
        if len(used) != len(set(used)):
            continue
        cost = 0.0
        ok = True
        for i, c in enumerate(combo):
            if c is None:
                cost += gates[i]
                continue
            d = float(np.linalg.norm(slots[i].pos - dets[c]["pos"]))
            if d > gates[i]:
                ok = False
                break
            cost += d
        if not ok:
            continue
        for i, j in itertools.combinations(range(n), 2):
            ci, cj = combo[i], combo[j]
            if ci is None or cj is None:
                continue
            before = np.sign(slots[i].pos[0] - slots[j].pos[0])
            after = np.sign(dets[ci]["pos"][0] - dets[cj]["pos"][0])
            if before and after and before != after:
                cost += order_w
        if cost < best_cost:
            best, best_cost = combo, cost
    return best


def run_slot_tracker(frames, game, half, ends, args, start_frame):
    fps = game["fps"]
    zm = zones_metres(game, half)
    roster = game["roster"]
    team_players = {}
    for pid, info in roster.items():
        team_players.setdefault(info["team"], []).append(pid)
    side_team = {end: team for team, end in ends.items()}
    tracks = {}           # team -> list of Slot
    names = {}            # team -> list of pid (slot i is player names[team][i])
    anchor_info = {}
    dt_default = None

    for fi, (frame, dets) in enumerate(frames):
        dt = (frame - frames[fi - 1][0]) / fps if fi else 0.1
        dt_default = dt_default or dt
        for side, team in side_team.items():
            sd = [d for d in dets if d["side"] == side]
            if team not in tracks:
                strong = [d for d in sd if d["eff"] >= args.high]
                late = frame - frames[0][0] > args.init_wait * fps
                if len(strong) >= 3 or (late and len(strong) >= 1):
                    pids = team_players[team]
                    C = np.array([[np.linalg.norm(d["pos"] - zm[p]) for p in pids] for d in strong])
                    r, c = linear_sum_assignment(C)
                    slots = [None] * len(pids)
                    for ri, ci in zip(r, c):
                        slots[ci] = Slot(strong[ri]["pos"])
                    for i, p in enumerate(pids):
                        if slots[i] is None:
                            slots[i] = Slot(zm[p])
                            slots[i].missed = 1
                    tracks[team] = slots
                    names[team] = list(pids)
                    anchor_info[team] = frame
                continue
            slots = tracks[team]
            for s in slots:
                s.predict(dt, args.decay)
            high = [d for d in sd if d["eff"] >= args.high]
            low = [d for d in sd if args.low <= d["eff"] < args.high]
            combo = assign_team(slots, high, args.gate, args.gate_grow, args.order_w)
            matched = {}
            if combo:
                for i, c in enumerate(combo):
                    if c is not None:
                        matched[i] = high[c]
            rest = [i for i in range(len(slots)) if i not in matched]
            if rest and low:
                sub = [slots[i] for i in rest]
                combo2 = assign_team(sub, low, args.gate * 0.7, args.gate_grow * 0.5, args.order_w)
                if combo2:
                    for k, c in enumerate(combo2):
                        if c is not None:
                            matched[rest[k]] = low[c]
            for i, s in enumerate(slots):
                if i in matched:
                    s.update(matched[i]["pos"], dt, args.max_speed)
                    s.hist.append((frame, s.pos.copy(), matched[i], "obs"))
                    continue
                # occluder-occludee: is this slot hidden inside a team-mate's box?
                cluster = None
                for j, d in matched.items():
                    if np.linalg.norm(s.pos - d["pos"]) < args.cluster_r:
                        cluster = d
                        break
                s.missed += 1
                if cluster is not None:
                    s.pos = 0.7 * s.pos + 0.3 * cluster["pos"]
                    s.vel *= 0.5
                    s.hist.append((frame, s.pos.copy(), None, "cluster"))
                else:
                    s.hist.append((frame, s.pos.copy(), None, "coast"))

    # ---- re-anchor identity on the team's defensive formation ----
    for team, slots in tracks.items():
        pids = names[team]
        a0 = anchor_info[team]
        a1 = min(a0 + args.anchor_s * fps, start_frame - 0.5 * fps)
        # clean defensive-formation frames: all three slots observed and
        # laterally separated - the moment the left/centre/right order is
        # trustworthy
        by_frame = {}
        for i, s in enumerate(slots):
            for f, p, d, st in s.hist:
                if f <= max(a1, a0 + 3):
                    by_frame.setdefault(f, {})[i] = (p, st)
        clean = [f for f, v in by_frame.items() if len(v) == len(slots)
                 and all(st == "obs" for p, st in v.values())
                 and min(abs(a[0][0] - b[0][0]) for a, b in
                         itertools.combinations(v.values(), 2)) > args.clean_sep]
        means = []
        for i, s in enumerate(slots):
            pts = [by_frame[f][i][0] for f in clean]
            if not pts:
                pts = [p for f, p, d, st in s.hist if f <= max(a1, a0 + 3) and st == "obs"]
            if not pts:
                pts = [p for f, p, d, st in s.hist[:5]] or [s.pos]
            means.append(np.median(pts, axis=0))
        # lateral position decides (wing/centre/wing); depth only breaks ties,
        # because the centre defends further forward than where they throw from
        C = np.array([[abs(m[0] - zm[p][0]) + args.depth_w * abs(m[1] - zm[p][1])
                       for p in pids] for m in means])
        r, c = linear_sum_assignment(C)
        names[team] = [pids[c[list(r).index(i)]] for i in range(len(slots))]
        anchor_info[team] = dict(frame=int(a0), cost=float(C[r, c].sum()), clean_frames=len(clean),
                                 lateral_order=[int(names[team][i]) for i in
                                                np.argsort([m[0] for m in means])])
    return tracks, names, anchor_info


# ---------------------------------------------------------------- naming
def nearest_zone(pos, zm, pids=None):
    pids = pids or list(zm)
    return min(pids, key=lambda p: np.linalg.norm(pos - zm[p]))


def release_thrower_dets(frames, start, hi, min_conf):
    out = []
    for frame, dets in frames:
        if start <= frame <= hi:
            for d in dets:
                if d["thrower"] >= min_conf:
                    out.append((frame, d))
    return out


def slot_answer(tracks, names, rel, frames, start, hi, game, args):
    votes = {}
    for frame, d in rel:
        best, bd = None, math.inf
        for team, slots in tracks.items():
            for i, s in enumerate(slots):
                for f, p, dd, st in s.hist:
                    if f != frame:
                        continue
                    if dd is d:
                        dist = 0.0
                    else:
                        dist = float(np.linalg.norm(p - d["pos"]))
                    if dist < bd:
                        best, bd = (team, i), dist
        if best is not None and bd < 1.5:
            votes[best] = votes.get(best, 0.0) + d["thrower"]
    if votes:
        team, i = max(votes, key=votes.get)
        h = tracks[team][i].hist
        integ = float(np.mean([st == "obs" for *_, st in h])) if h else 0.0
        return names[team][i], "detector", integ
    # fallback: the thrower is the one moving and standing
    fps = game["fps"]
    scores = {}
    for team, slots in tracks.items():
        for i, s in enumerate(slots):
            seg = [(f, p, d) for f, p, d, st in s.hist if start - fps <= f <= hi]
            if len(seg) < 2:
                continue
            path = sum(np.linalg.norm(seg[k + 1][1] - seg[k][1]) for k in range(len(seg) - 1))
            up = [1.0 if (d is not None and d["flat"] < 0.8) else 0.0 for f, p, d in seg if f >= start]
            scores[(team, i)] = 0.4 * path / 3.0 + 0.6 * (np.mean(up) if up else 0.0)
    if not scores:
        return None, "none", 0.0
    team, i = max(scores, key=scores.get)
    return names[team][i], "motion+posture", 0.0


def boxmot_answer(kind, frames, rel, start, game, half, ends, args):
    from boxmot.trackers import ByteTrack, OcSort
    fps = game["fps"]
    img = np.zeros((game["height"], game["width"], 3), np.uint8)
    if kind == "ocsort":
        tr = OcSort(min_conf=args.low, det_thresh=args.high, max_age=60, min_hits=1,
                    iou_threshold=0.2, delta_t=3, inertia=0.2, use_byte=True)
    else:
        tr = ByteTrack(min_conf=args.low, track_thresh=args.high, match_thresh=0.9,
                       track_buffer=60, frame_rate=10, min_hits=1)
    hist = {}            # track id -> [(frame, pos)]
    det_track = {}       # id(det) -> track id
    for frame, dets in frames:
        if dets:
            arr = np.array([[*d["box"], min(0.99, d["eff"]), 0] for d in dets], float)
        else:
            arr = np.zeros((0, 6))
        out = tr.update(arr, img)
        for row in out:
            tid, di = int(row[4]), int(row[7])
            if 0 <= di < len(dets):
                hist.setdefault(tid, []).append((frame, dets[di]["pos"]))
                det_track[id(dets[di])] = tid
    votes = {}
    for frame, d in rel:
        tid = det_track.get(id(d))
        if tid is not None:
            votes[tid] = votes.get(tid, 0.0) + d["thrower"]
    if not votes:
        return None, None
    tid = max(votes, key=votes.get)
    h = hist[tid]
    zm = zones_metres(game, half)
    side = "top" if np.mean([p[1] for f, p in h[-5:]]) < COURT_L_M / 2 else "bottom"
    team = next(t for t, e in ends.items() if e == side)
    pids = [p for p, i in game["roster"].items() if i["team"] == team]
    t0 = h[0][0]
    t1 = t0 + fps
    carried = (frames[-1][0] - t0) / fps
    # tracks on this side alive during the thrower track's first second
    means = {}
    for k, hk in hist.items():
        pts = [p for f, p in hk if t0 <= f <= t1 and (p[1] < COURT_L_M / 2) == (side == "top")]
        if pts:
            means[k] = np.mean(pts, axis=0)
    means[tid] = np.mean([p for f, p in h if f <= t1], axis=0)
    keys = sorted(means, key=lambda k: -len(hist[k]))[:3]
    if tid not in keys:
        keys = keys[:2] + [tid]
    C = np.array([[np.linalg.norm(means[k] - zm[p]) for p in pids] for k in keys])
    r, c = linear_sum_assignment(C)
    ans = None
    for ri, ci in zip(r, c):
        if keys[ri] == tid:
            ans = pids[ci]
    return ans, carried


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--high", type=float, default=0.35)
    ap.add_argument("--low", type=float, default=0.12)
    ap.add_argument("--fg-boost", type=float, default=0.15)
    ap.add_argument("--gate", type=float, default=1.5, help="metres")
    ap.add_argument("--gate-grow", type=float, default=0.15)
    ap.add_argument("--order-w", type=float, default=0.4, help="metres-equivalent")
    ap.add_argument("--cluster-r", type=float, default=1.0)
    ap.add_argument("--decay", type=float, default=0.3)
    ap.add_argument("--max-speed", type=float, default=7.0)
    ap.add_argument("--init-wait", type=float, default=1.5)
    ap.add_argument("--anchor-s", type=float, default=4.0)
    ap.add_argument("--clean-sep", type=float, default=1.2)
    ap.add_argument("--depth-w", type=float, default=0.25)
    ap.add_argument("--thrower-conf", type=float, default=0.15)
    ap.add_argument("--no-boxmot", action="store_true")
    ap.add_argument("--tag", default="default")
    add_game_arg(ap)
    args = ap.parse_args()

    game = load_game(args.game)
    results = []
    for t in game["throws"]:
        path = game["cache"] / "dets" / f"{t.throw_id}.pkl"
        if not path.exists():
            continue
        data = pickle.load(open(path, "rb"))
        half = half_of(t.start_frame, game)
        ends = team_ends(game, half)
        zm = zones_metres(game, half)
        frames = [(r["frame"], fuse(r, game, args)) for r in data["frames"]]
        rel = release_thrower_dets(frames, t.start_frame, data["hi"], args.thrower_conf)

        rec = dict(throw_id=t.throw_id, half=half, start=t.start_mmss,
                   n_thrower_dets=len(rel))
        # position arm (production logic on these detections)
        if rel:
            votes = {}
            for f, d in rel:
                p = nearest_zone(d["pos"], zm)
                votes[p] = votes.get(p, 0.0) + d["thrower"]
            rec["position"] = max(votes, key=votes.get)
        else:
            rec["position"] = None

        # ablation: one-to-one lateral matching AT RELEASE, no tracking - does
        # the gain come from the Hungarian constraint or from carrying identity?
        if rel:
            votes = {}
            for f, d in rel:
                fd = dict(frames)[f]
                team = next(tm for tm, e in ends.items() if e == d["side"])
                pids = [q for q, i in game["roster"].items() if i["team"] == team]
                side = sorted([x for x in fd if x["side"] == d["side"]], key=lambda x: -x["eff"])[:3]
                if not any(x is d for x in side):
                    side = side[:2] + [d]
                C = np.array([[abs(x["pos"][0] - zm[q][0]) + args.depth_w * abs(x["pos"][1] - zm[q][1])
                               for q in pids] for x in side])
                r, c = linear_sum_assignment(C)
                for ri, ci in zip(r, c):
                    if side[ri] is d:
                        votes[pids[ci]] = votes.get(pids[ci], 0.0) + d["thrower"]
            rec["release_hungarian"] = max(votes, key=votes.get) if votes else None
        else:
            rec["release_hungarian"] = None

        tracks, names, anchor = run_slot_tracker(frames, game, half, ends, args, t.start_frame)
        pid, how, strength = slot_answer(tracks, names, rel, frames, t.start_frame, data["hi"], game, args)
        rec["slot"] = pid
        rec["slot_how"] = how
        rec["slot_integrity"] = round(float(strength), 3)
        rec["slot_anchor"] = {k: v for k, v in anchor.items()}
        rec["lookback_s"] = round((t.start_frame - data["lo"]) / game["fps"], 2)
        # how much of the window each slot spent hidden in a cluster
        rec["cluster_frac"] = round(float(np.mean([st == "cluster" for sl in tracks.values()
                                                   for s in sl for *_, st in s.hist] or [0])), 3)
        if not args.no_boxmot:
            for kind in ("ocsort", "bytetrack"):
                a, carried = boxmot_answer(kind, frames, rel, t.start_frame, game, half, ends, args)
                rec[kind] = a
                rec[f"{kind}_carried_s"] = None if carried is None else round(carried, 2)
        results.append(rec)

    game["out"].mkdir(parents=True, exist_ok=True)
    path = game["out"] / f"poc_predictions_{args.tag}.json"
    path.write_text(json.dumps(results, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"wrote {path} ({len(results)} throws)")


if __name__ == "__main__":
    main()
