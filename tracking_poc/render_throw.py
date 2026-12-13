"""
Render one throw's slot tracking to an mp4: boxes coloured by identity on the
broadcast frame, plus a top-down court minimap. For eyeballing failures.

    python3 tracking_poc/render_throw.py throw_18 --game <game>
"""

from __future__ import annotations

import argparse
import pickle

import cv2
import numpy as np

import track_identify as T
from common import add_game_arg, COURT_L_M, COURT_W_M, half_of, load_game, team_ends, zones_metres

COLOURS = {1: (60, 60, 255), 2: (60, 200, 255), 3: (60, 255, 120),
           4: (255, 120, 60), 5: (255, 60, 200), 6: (200, 200, 60)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("throw_id")
    add_game_arg(ap)
    args, _ = ap.parse_known_args()
    import sys
    sys.argv = [sys.argv[0]]
    defaults = dict(high=0.35, low=0.12, fg_boost=0.15, gate=1.5, gate_grow=0.15,
                    order_w=0.4, cluster_r=1.0, decay=0.3, max_speed=7.0, init_wait=1.5,
                    anchor_s=4.0, clean_sep=1.2, depth_w=0.25, thrower_conf=0.15)
    a = argparse.Namespace(**defaults)

    g = load_game(args.game)
    t = next(x for x in g["throws"] if x.throw_id == args.throw_id)
    d = pickle.load(open(g["cache"] / "dets" / f"{t.throw_id}.pkl", "rb"))
    half = half_of(t.start_frame, g)
    frames = [(r["frame"], T.fuse(r, g, a)) for r in d["frames"]]
    tracks, names, anchor = T.run_slot_tracker(frames, g, half, team_ends(g, half), a, t.start_frame)
    zm = zones_metres(g, half)
    pos = {}
    for team, slots in tracks.items():
        for i, s in enumerate(slots):
            for f, p, dd, st in s.hist:
                pos.setdefault(f, []).append((names[team][i], p, dd, st))

    g["out"].mkdir(parents=True, exist_ok=True)
    path = g["out"] / f"render_{t.throw_id}.mp4"
    cap = cv2.VideoCapture(g["cfg"].video)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280 + 200, 720))
    scale = 360 / COURT_L_M
    for f, _ in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            break
        mini = np.full((720, 200, 3), 40, np.uint8)
        ox, oy = 20, 180
        cv2.rectangle(mini, (ox, oy), (ox + int(COURT_W_M * scale), oy + int(COURT_L_M * scale)), (200, 200, 200), 1)
        cv2.line(mini, (ox, oy + 180), (ox + int(COURT_W_M * scale), oy + 180), (120, 120, 120), 1)
        for pid, z in zm.items():
            cv2.drawMarker(mini, (ox + int(z[0] * scale), oy + int(z[1] * scale)), COLOURS[pid], cv2.MARKER_CROSS, 10, 1)
        for pid, p, dd, st in pos.get(f, []):
            c = COLOURS[pid]
            cv2.circle(mini, (ox + int(p[0] * scale), oy + int(p[1] * scale)), 5, c, -1 if st == "obs" else 1)
            if dd is not None:
                x1, y1, x2, y2 = map(int, dd["box"])
                cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
                cv2.putText(img, g["roster"][pid]["name"], (x1, y1 - 4), 0, 0.5, c, 1)
        phase = "RELEASE" if f >= t.start_frame else "pre-throw"
        cv2.putText(img, f"{t.throw_id} {t.start_mmss} f{f} {phase}", (10, 25), 0, 0.7, (255, 255, 255), 2)
        vw.write(np.hstack([img, mini]))
    vw.release()
    print(f"wrote {path}  anchor={anchor}")


if __name__ == "__main__":
    main()
