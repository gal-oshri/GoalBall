"""
Run the whole POC for one game folder, start to finish.

    python3 tracking_poc/run_game.py tur_isr
    python3 tracking_poc/run_game.py --list

Steps (each is skipped when its output already exists; --redo NAME re-runs it):
    check       video, court corners, home zones present?   (says what to do if not)
    production  goalball-thrower-id predict_throwers.py  -> games/<g>/out/production_rerun.json
    detect      detect_cache.py   (the slow one: ~6 s per throw on an M4 Pro)
    track       track_identify.py -> games/<g>/out/poc_predictions_default.json
    compare     compare.py        -> accuracy if labels.csv exists, else arm agreement
    video       render_game.py    (only with --video; whole-match tracker video)
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from common import GAMES, PKG, ROOT, load_game

PY = sys.executable


def run(cmd, cwd):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=str(cwd))
    if r.returncode:
        raise SystemExit(f"step failed (exit {r.returncode})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--redo", default="", help="comma list: production,detect,track")
    ap.add_argument("--video", action="store_true", help="also render the whole-match video")
    ap.add_argument("--skip-production", action="store_true")
    args = ap.parse_args()
    if args.list or not args.game:
        for p in sorted(GAMES.iterdir()):
            if (p / "game.json").exists():
                vids = [v.name for v in p.glob("*") if v.suffix.lower() in (".mp4", ".mov", ".mkv", ".avi")]
                print(f"  {p.name:26s} video: {vids[0] if vids else 'MISSING'}")
        return
    redo = set(filter(None, args.redo.split(",")))

    g = load_game(args.game)            # stops here with instructions if setup is missing
    out, cache = g["out"], g["cache"]
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n== {g['cfg'].name}: {len(g['throws'])} throws, "
          f"{len(g['labels'])} labels, video {g['cfg'].video}")

    prod = out / "production_rerun.json"
    if not args.skip_production and (not prod.exists() or "production" in redo):
        cmd = [PY, "scripts/predict_throwers.py", "--config", g["config_path"],
               "--video", g["cfg"].video, "--predictions", prod, "--quiet"]
        if not g["cfg"].half2_start:
            cmd += ["--half", "1"]
        run(cmd, PKG)

    dets = cache / "dets"
    have = len(list(dets.glob("*.pkl"))) if dets.exists() else 0
    if have < len(g["throws"]) or "detect" in redo:
        if "detect" in redo and dets.exists():
            for p in dets.glob("*.pkl"):
                p.unlink()
        run([PY, "detect_cache.py", "--game", args.game], ROOT)

    preds = out / "poc_predictions_default.json"
    if not preds.exists() or "track" in redo or "detect" in redo:
        run([PY, "track_identify.py", "--game", args.game], ROOT)

    run([PY, "compare.py", "--game", args.game], ROOT)
    if args.video:
        run([PY, "render_game.py", "--game", args.game], ROOT)


if __name__ == "__main__":
    main()
