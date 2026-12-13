"""
Whole-game tracker video: every player's OC-SORT box (no Re-ID) on the
broadcast frame, coloured by track id, plus a top-down court minimap and a
HUD with the current throw, the label, production's answer and the POC's.

Two passes, so you can re-render cheaply with different drawing options:

  1. DETECT  goalball detector + YOLOv8-pose (960 px) + MOG2 on every
             --stride'th frame of the range, cached per minute in
             games/<game>/cache/game/  (resumable; the slow pass, roughly as
             long as the match on an M4 Pro)
  2. TRACK + RENDER  fuse() exactly as track_identify.py does, feed one
             OC-SORT tracker per half (reset at half-time), write the mp4

    python3 tracking_poc/render_game.py --game <game>                  # whole match
    python3 tracking_poc/render_game.py --game <game> --start 05:00 --end 07:00
    python3 tracking_poc/render_game.py --game <game> --tracker bytetrack --scale 0.75

What you see
    box colour / "#12"   OC-SORT track id (stable colour per id)
    thick red + THROWER  the goalball detector's throwing_player class fired
    "AAA ~AAA-B"         team = which end of the court the floor point is in;
                         "~name" = one-to-one lateral match of that end's
                         three tracks to the home zones in THIS frame (the
                         'release Hungarian' idea, live). It is a topological
                         guess, not a tracked identity - watch it flip when
                         players cross.
    dashed box           track kept alive by the tracker with no detection
                         this frame (coasting through an occlusion)
    minimap              floor points in metres; crosses = home zones
    HUD                  throw id, label, production and POC answers while a
                         throw is in its release window
"""

from __future__ import annotations

import argparse
import json
import pickle
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import track_identify as T
from common import add_game_arg, COURT_L_M, COURT_W_M, PROJECT, half_of, load_game, team_ends, zones_metres
from detect_cache import fg_ratio

DEFAULTS = dict(high=0.35, low=0.12, fg_boost=0.15, thrower_conf=0.15, depth_w=0.25)


def mmss(s: str, fps: float) -> int:
    m, sec = s.split(":")
    return int(round((int(m) * 60 + float(sec)) * fps))


def colour(tid: int):
    rng = np.random.default_rng(tid * 7919)
    h = int(rng.integers(0, 180))
    hsv = np.uint8([[[h, 200, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


# ------------------------------------------------------------------ pass 1
def detect(game, lo, hi, args):
    """Run both detectors over [lo, hi], cached in one-minute chunks."""
    fps = game["fps"]
    chunk = int(round(60 * fps))
    outdir = game["cache"] / "game" / f"s{args.stride}_p{args.pose_imgsz}"
    outdir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in range(lo // chunk, hi // chunk + 1)
            if not (outdir / f"m{c:02d}.pkl").exists()]
    if todo:
        from ultralytics import YOLO
        gb = YOLO(str(PROJECT / "Model Weights" / "best.pt"))
        pose = YOLO(str(PROJECT / "yolov8m-pose.pt"))
        cap = cv2.VideoCapture(game["cfg"].video)
        t0 = time.time()
        for k, c in enumerate(todo):
            a, b = c * chunk, (c + 1) * chunk - 1
            bgs = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=False)
            warm = max(0, a - int(2 * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, warm)
            frames, idx = [], warm
            while idx <= b:
                ok, frame = cap.read()
                if not ok:
                    break
                mask = bgs.apply(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA))
                if idx >= a and idx % args.stride == 0:
                    frames.append((idx, frame, mask))
                idx += 1
            recs = []
            for s in range(0, len(frames), 16):
                batch = frames[s:s + 16]
                imgs = [f for _, f, _ in batch]
                rg = gb(imgs, classes=[0, 1], conf=0.05, verbose=False, device=args.device)
                rp = pose(imgs, classes=[0], conf=0.05, imgsz=args.pose_imgsz, verbose=False, device=args.device)
                for (fi, img, mask), g1, p1 in zip(batch, rg, rp):
                    H, W = img.shape[:2]
                    sx, sy = 640 / W, 360 / H
                    gbb = g1.boxes.xyxy.cpu().numpy()
                    pb = p1.boxes.xyxy.cpu().numpy()
                    kp = p1.keypoints.data.cpu().numpy() if p1.keypoints is not None and len(pb) else np.zeros((0, 17, 3))
                    recs.append(dict(
                        frame=fi,
                        gb_boxes=gbb.astype(np.float32),
                        gb_conf=g1.boxes.conf.cpu().numpy().astype(np.float32),
                        gb_cls=g1.boxes.cls.cpu().numpy().astype(np.int8),
                        gb_fg=fg_ratio(mask, gbb, sx, sy),
                        pose_boxes=pb.astype(np.float32),
                        pose_conf=p1.boxes.conf.cpu().numpy().astype(np.float32),
                        pose_kpts=kp.astype(np.float32),
                        pose_fg=fg_ratio(mask, pb, sx, sy)))
            with open(outdir / f"m{c:02d}.pkl", "wb") as f:
                pickle.dump(recs, f)
            el = (time.time() - t0) / 60
            print(f"  detect minute {c:02d}  [{k + 1}/{len(todo)}]  {len(recs)} frames  "
                  f"{el:.1f} min elapsed, ~{el / (k + 1) * (len(todo) - k - 1):.0f} min left", flush=True)
        cap.release()
    recs = []
    for c in range(lo // chunk, hi // chunk + 1):
        recs += [r for r in pickle.load(open(outdir / f"m{c:02d}.pkl", "rb")) if lo <= r["frame"] <= hi]
    return recs


# ------------------------------------------------------------------ pass 2
def make_tracker(kind, a):
    from boxmot.trackers import ByteTrack, OcSort
    if kind == "ocsort":
        return OcSort(min_conf=a.low, det_thresh=a.high, max_age=60, min_hits=1,
                      iou_threshold=0.2, delta_t=3, inertia=0.2, use_byte=True)
    return ByteTrack(min_conf=a.low, track_thresh=a.high, match_thresh=0.9,
                     track_buffer=60, frame_rate=10, min_hits=1)


def throw_info(game, args):
    """Per throw: window + label + production + POC answers, for the HUD."""
    fps = game["fps"]
    labels = {t: r.get("thrower_player_id") for t, r in game["labels"].items()}
    prod, poc = {}, {}
    p = game["out"] / "production_rerun.json"
    if p.exists():
        prod = {r["throw_id"]: r.get("thrower_id") for r in json.loads(p.read_text())}
    p = game["out"] / f"poc_predictions_{args.poc_tag}.json"
    if not p.exists():
        p = game["out"] / "poc_predictions_default.json"
    if p.exists():
        poc = {r["throw_id"]: r for r in json.loads(p.read_text())}
    out = []
    for t in game["throws"]:
        out.append(dict(t=t, lo=t.start_frame - int(1.0 * fps),
                        hi=t.start_frame + max(int(1.5 * fps), int(0.6 * t.span)),
                        label=labels.get(t.throw_id), prod=prod.get(t.throw_id),
                        poc=poc.get(t.throw_id, {})))
    return out


def name_of(game, pid):
    try:
        return game["roster"][int(pid)]["name"]
    except (TypeError, ValueError, KeyError):
        return "-"


def dashed_rect(img, p1, p2, c, t=1, dash=8):
    x1, y1 = p1
    x2, y2 = p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), c, t)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), c, t)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), c, t)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), c, t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="00:00")
    ap.add_argument("--end", default=None, help="mm:ss, default end of video")
    ap.add_argument("--stride", type=int, default=3, help="every Nth frame (3 = ~10 fps)")
    ap.add_argument("--pose-imgsz", type=int, default=960)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tracker", choices=["ocsort", "bytetrack"], default="ocsort")
    ap.add_argument("--scale", type=float, default=1.0, help="output size factor")
    ap.add_argument("--no-names", action="store_true", help="hide the live ~name guess")
    ap.add_argument("--show-raw", action="store_true", help="also draw unmatched raw detections (grey)")
    ap.add_argument("--poc-tag", default="default")
    ap.add_argument("--detect-only", action="store_true")
    ap.add_argument("--out", default=None)
    add_game_arg(ap)
    args = ap.parse_args()
    a = argparse.Namespace(**DEFAULTS)

    game = load_game(args.game)
    fps, W, H = game["fps"], game["width"], game["height"]
    cap = cv2.VideoCapture(game["cfg"].video)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lo = mmss(args.start, fps)
    hi = min(n_frames - 1, mmss(args.end, fps)) if args.end else n_frames - 1
    print(f"range {args.start} -> {args.end or 'end'}  (frames {lo}..{hi})", flush=True)

    recs = detect(game, lo, hi, args)
    if args.detect_only:
        return
    throws = throw_info(game, args)
    roster = game["roster"]

    game["out"].mkdir(parents=True, exist_ok=True)
    path = game["out"] / (args.out or f"game_{args.tracker}_{args.start.replace(':', '')}"
                  f"_{(args.end or 'end').replace(':', '')}.mp4")
    mini_w = 220
    ow, oh = int((W + mini_w) * args.scale), int(H * args.scale)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps / args.stride, (ow, oh))
    scale_m = min((H - 140) / COURT_L_M, (mini_w - 50) / COURT_W_M)

    tracker, cur_half, last_seen, pos_idx = None, None, {}, None
    zm, ends, side_team = None, None, None
    t0 = time.time()
    for n, rec in enumerate(recs):
        f = rec["frame"]
        half = half_of(f, game)
        if half != cur_half:                      # new half: new ends, fresh tracker
            cur_half = half
            tracker = make_tracker(args.tracker, a)
            zm = zones_metres(game, half)
            ends = team_ends(game, half)
            side_team = {e: t for t, e in ends.items()}
        dets = T.fuse(rec, game, a)
        arr = (np.array([[*d["box"], min(0.99, d["eff"]), 0] for d in dets], float)
               if dets else np.zeros((0, 6)))
        out = tracker.update(arr, np.zeros((H, W, 3), np.uint8))

        # sequential read (seeking every frame is ~10x slower)
        if pos_idx is None or f < pos_idx or f - pos_idx > 300:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            pos_idx = f
        while pos_idx < f:
            cap.grab()
            pos_idx += 1
        ok, img = cap.read()
        pos_idx += 1
        if not ok:
            break

        # tracks this frame: matched to a detection, or coasting (det index -1)
        shown = []
        used = set()
        for row in out:
            x1, y1, x2, y2, tid = row[:5]
            di = int(row[7]) if len(row) > 7 else -1
            d = dets[di] if 0 <= di < len(dets) else None
            if d is not None:
                used.add(di)
                pos = d["pos"]
                last_seen[int(tid)] = pos
            else:
                pos = last_seen.get(int(tid))
            shown.append(dict(tid=int(tid), box=(x1, y1, x2, y2), det=d, pos=pos))

        # live topological naming: per end, the 3 tracks with detections,
        # matched one-to-one to that team's home zones on lateral distance
        guess = {}
        if not args.no_names:
            for side, team in side_team.items():
                cand = [s for s in shown if s["det"] is not None and s["det"]["side"] == side]
                cand = sorted(cand, key=lambda s: -s["det"]["eff"])[:3]
                if not cand:
                    continue
                pids = [p for p, i in roster.items() if i["team"] == team]
                C = np.array([[abs(s["pos"][0] - zm[p][0]) + a.depth_w * abs(s["pos"][1] - zm[p][1])
                               for p in pids] for s in cand])
                r, c = linear_sum_assignment(C)
                for ri, ci in zip(r, c):
                    guess[cand[ri]["tid"]] = roster[pids[ci]]["name"]

        if args.show_raw:
            for i, d in enumerate(dets):
                if i not in used:
                    x1, y1, x2, y2 = map(int, d["box"])
                    cv2.rectangle(img, (x1, y1), (x2, y2), (120, 120, 120), 1)

        for s in shown:
            c = colour(s["tid"])
            x1, y1, x2, y2 = map(int, s["box"])
            d = s["det"]
            thrower = d is not None and d["thrower"] >= a.thrower_conf
            if d is None:
                dashed_rect(img, (x1, y1), (x2, y2), c, 1)
            else:
                cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            if thrower:
                cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 0, 255), 3)
            team = side_team.get(d["side"]) if d is not None else ""
            txt = f"#{s['tid']} {team}"
            if s["tid"] in guess:
                txt += f" ~{guess[s['tid']]}"
            if thrower:
                txt += f" THROWER {d['thrower']:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, 0, 0.45, 1)
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), c, -1)
            cv2.putText(img, txt, (x1 + 2, y1 - 4), 0, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

        # minimap
        mini = np.full((H, mini_w, 3), 35, np.uint8)
        ox, oy = 25, 90
        cw, cl = int(COURT_W_M * scale_m), int(COURT_L_M * scale_m)
        cv2.rectangle(mini, (ox, oy), (ox + cw, oy + cl), (200, 200, 200), 1)
        cv2.line(mini, (ox, oy + cl // 2), (ox + cw, oy + cl // 2), (110, 110, 110), 1)
        for side, team in side_team.items():
            y = oy - 8 if side == "top" else oy + cl + 18
            cv2.putText(mini, team, (ox + cw // 2 - 15, y), 0, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
        for pid, z in zm.items():
            p = (ox + int(z[0] * scale_m), oy + int(z[1] * scale_m))
            cv2.drawMarker(mini, p, (200, 200, 200), cv2.MARKER_CROSS, 10, 1)
            cv2.putText(mini, roster[pid]["name"][-1], (p[0] + 5, p[1] - 4), 0, 0.35, (160, 160, 160), 1)
        for s in shown:
            if s["pos"] is None:
                continue
            p = (ox + int(np.clip(s["pos"][0], -0.5, 9.5) * scale_m),
                 oy + int(np.clip(s["pos"][1], -1, 19) * scale_m))
            filled = s["det"] is not None
            cv2.circle(mini, p, 5, colour(s["tid"]), -1 if filled else 1)
            if filled and s["det"]["thrower"] >= a.thrower_conf:
                cv2.circle(mini, p, 9, (0, 0, 255), 2)
            cv2.putText(mini, str(s["tid"]), (p[0] + 6, p[1] + 4), 0, 0.35, (230, 230, 230), 1)

        # HUD
        secs = f / fps
        hud = [f"{int(secs // 60):02d}:{secs % 60:04.1f}  half {half}  {args.tracker} (no Re-ID)  "
               f"{len(shown)} tracks"]
        act = next((x for x in throws if x["lo"] <= f <= x["hi"]), None)
        if act:
            t = act["t"]
            ph = "release" if f >= t.start_frame else "pre-throw"
            hud.append(f"{t.throw_id} @ {t.start_mmss} ({ph})  label: {name_of(game, act['label'])}")
            pc = act["poc"]
            hud.append(f"production: {name_of(game, act['prod'])}   poc ocsort: {name_of(game, pc.get('ocsort'))}"
                       f"   release-hungarian: {name_of(game, pc.get('release_hungarian'))}")
        for i, line in enumerate(hud):
            y = 26 + i * 24
            cv2.putText(img, line, (10, y), 0, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, line, (10, y), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        frame_out = np.hstack([img, mini])
        if args.scale != 1.0:
            frame_out = cv2.resize(frame_out, (ow, oh), interpolation=cv2.INTER_AREA)
        vw.write(frame_out)
        if n % 600 == 0:
            print(f"  render {n}/{len(recs)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    vw.release()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
