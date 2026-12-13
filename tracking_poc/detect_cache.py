"""
Stage 1 - run the detectors once over every throw's tracking window and cache.

For each throw the window runs from the moment its team was last DEFENDING
(the previous throw's start, normally the opponent's throw, capped at
--lookback seconds) to the end of the release window (first 60% of the throw).
That look-back is the whole point of the POC: at the anchor the attacking
team is lying in its defensive formation, where each player is in their own
zone and the left/centre/right order is reliable. Tracking carries identity
from there to the release, instead of guessing it from the release position.

Per sampled frame (every --stride frames, ~10 fps by default) we store:
    gb_*    the goalball-trained detector (Model Weights/best.pt):
            class 0 throwing_player, class 1 defending_player, low conf kept
            (ByteTrack-style: the tracker decides what low scores are worth)
    pose_*  YOLOv8m-pose: person boxes + 17 COCO keypoints (head/ankles)
    (pose runs at --pose-imgsz 960 so players at the far end are found)
    *_fg    fraction of each box that the MOG2 background model calls
            foreground (static camera => cheap verification of weak boxes)

Resumable: throws already in cache/dets are skipped.

    python3 tracking_poc/detect_cache.py --game <game>              # all throws
    python3 tracking_poc/detect_cache.py --game <game> --limit 5    # quick test
"""

from __future__ import annotations

import argparse
import pickle
import time

import cv2
import numpy as np

from common import PROJECT, add_game_arg, load_game


def fg_ratio(mask, boxes, sx, sy):
    out = []
    for x1, y1, x2, y2 in boxes:
        a, b = int(x1 * sx), int(y1 * sy)
        c, d = max(a + 1, int(x2 * sx)), max(b + 1, int(y2 * sy))
        patch = mask[b:d, a:c]
        out.append(float((patch > 0).mean()) if patch.size else 0.0)
    return np.array(out, dtype=np.float32)


def windows(game, lookback_s: float, min_lookback_s: float, release_fraction: float):
    fps = game["fps"]
    throws = game["throws"]
    out = []
    for i, t in enumerate(throws):
        lo = t.start_frame - int(lookback_s * fps)
        if i > 0:
            prev = throws[i - 1].start_frame
            lo = max(lo, prev)
        lo = min(lo, t.start_frame - int(min_lookback_s * fps))
        hi = t.start_frame + max(1, int(t.span * release_fraction))
        # never straddle half-time: different ends, different zones
        h2 = game["half2_frame"]
        if lo < h2 <= t.start_frame:
            lo = h2
        out.append((t, max(0, lo), hi))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookback", type=float, default=12.0)
    ap.add_argument("--min-lookback", type=float, default=3.0)
    ap.add_argument("--release-fraction", type=float, default=0.6)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--pose-imgsz", type=int, default=960)
    ap.add_argument("--out", default="dets")
    add_game_arg(ap)
    args = ap.parse_args()

    from ultralytics import YOLO
    game = load_game(args.game)
    gb = YOLO(str(PROJECT / "Model Weights" / "best.pt"))
    pose = YOLO(str(PROJECT / "yolov8m-pose.pt"))
    outdir = game["cache"] / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(game["cfg"].video)
    todo = windows(game, args.lookback, args.min_lookback, args.release_fraction)
    if args.limit:
        todo = todo[: args.limit]
    t0 = time.time()
    for k, (throw, lo, hi) in enumerate(todo):
        path = outdir / f"{throw.throw_id}.pkl"
        if path.exists():
            continue
        bgs = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25,
                                                 detectShadows=False)
        # warm the background model up for 2 s before the window
        warm = max(0, lo - int(2 * game["fps"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, warm)
        frames = []
        idx = warm
        while idx <= hi:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            mask = bgs.apply(small)
            if idx >= lo and (idx - lo) % args.stride == 0:
                frames.append((idx, frame, mask))
            idx += 1

        records = []
        imgs = [f for _, f, _ in frames]
        gb_res, pose_res = [], []
        for s in range(0, len(imgs), 16):
            batch = imgs[s:s + 16]
            gb_res += gb(batch, classes=[0, 1], conf=0.05, verbose=False,
                         device=args.device)
            pose_res += pose(batch, classes=[0], conf=0.05, imgsz=args.pose_imgsz, verbose=False,
                             device=args.device)
        H, W = imgs[0].shape[:2] if imgs else (720, 1280)
        sx, sy = 640 / W, 360 / H
        for (idx, _, mask), rg, rp in zip(frames, gb_res, pose_res):
            gbb = rg.boxes.xyxy.cpu().numpy() if rg.boxes is not None else np.zeros((0, 4))
            pb = rp.boxes.xyxy.cpu().numpy() if rp.boxes is not None else np.zeros((0, 4))
            kp = (rp.keypoints.data.cpu().numpy()
                  if rp.keypoints is not None and len(pb) else np.zeros((0, 17, 3)))
            records.append(dict(
                frame=idx,
                gb_boxes=gbb.astype(np.float32),
                gb_conf=rg.boxes.conf.cpu().numpy().astype(np.float32) if len(gbb) else np.zeros(0, np.float32),
                gb_cls=rg.boxes.cls.cpu().numpy().astype(np.int8) if len(gbb) else np.zeros(0, np.int8),
                gb_fg=fg_ratio(mask, gbb, sx, sy),
                pose_boxes=pb.astype(np.float32),
                pose_conf=rp.boxes.conf.cpu().numpy().astype(np.float32) if len(pb) else np.zeros(0, np.float32),
                pose_kpts=kp.astype(np.float32),
                pose_fg=fg_ratio(mask, pb, sx, sy),
            ))
        with open(path, "wb") as f:
            pickle.dump(dict(throw_id=throw.throw_id, start=throw.start_frame,
                             end=throw.end_frame, lo=lo, hi=hi, stride=args.stride,
                             width=W, height=H, frames=records), f)
        el = time.time() - t0
        print(f"[{k + 1}/{len(todo)}] {throw.throw_id} {throw.start_mmss} "
              f"{len(records)} frames  elapsed {el / 60:.1f} min", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
