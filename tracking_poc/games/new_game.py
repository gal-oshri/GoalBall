"""
Create a match folder from the upstream throw detector's throws file.

    python3 tracking_poc/games/new_game.py <game> --throws <file.csv|.xlsx> \\
        --teams <TEAM1> <TEAM2> [--half2 MM:SS] [--title "TEAM1 vs TEAM2"]

Writes
    games/<game>/original/<file as received>   untouched copy
    games/<game>/throws.csv                    cleaned copy the pipeline reads
    games/<game>/game.json                     production-style config

Cleaning (everything else is passed through untouched):
    * times written as "25:26:00" (an Excel mm:ss -> h:mm:ss artefact) become "25:26"
    * a quoted file path pasted at the start of a team column is removed
    * xlsx -> csv

The roster is a placeholder: <TEAM1>-A/B/C are ids 1-3, <TEAM2>-A/B/C are
ids 4-6. Rename the players in game.json if you want real names.
Without --half2 the whole video is treated as one half.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
REL = "../tracking_poc/games"   # config paths resolve against goalball-thrower-id/
TIME_COL = "Start Time (mm:ss)"


def clean_time(t: str) -> str:
    t = str(t).strip()
    m = re.fullmatch(r"(\d{1,2}):(\d{2}):00", t)
    if m and int(m.group(1)) < 60:
        return f"{m.group(1)}:{m.group(2)}"
    return t


def clean_team(t) -> str:
    t = "" if pd.isna(t) else str(t)
    return re.sub(r'^".*"', "", t).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game", help="folder name, e.g. isr_can (letters, digits, _ or -)")
    ap.add_argument("--throws", required=True, help="the throws file (.csv or .xlsx)")
    ap.add_argument("--teams", nargs=2, required=True, metavar=("TEAM1", "TEAM2"))
    ap.add_argument("--half2", default=None, help="MM:SS when the teams change ends")
    ap.add_argument("--title", default=None)
    ap.add_argument("--force", action="store_true", help="overwrite an existing game.json")
    args = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.game):
        raise SystemExit("game name: letters, digits, _ or - only")
    f = pathlib.Path(args.throws).expanduser()
    if not f.exists():
        raise SystemExit(f"throws file not found: {f}")
    d = HERE / args.game
    if (d / "game.json").exists() and not args.force:
        raise SystemExit(f"{d / 'game.json'} exists (use --force to overwrite)")
    (d / "original").mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, d / "original" / f.name)

    df = (pd.read_csv(f, dtype=str, keep_default_na=False) if f.suffix.lower() == ".csv"
          else pd.read_excel(f, dtype=str).fillna(""))
    if TIME_COL not in df.columns:
        raise SystemExit(f"no '{TIME_COL}' column in {f.name}; columns: {list(df.columns)}")
    df[TIME_COL] = df[TIME_COL].map(clean_time)
    for col in ("Throwing Team", "Defending Team"):
        if col in df.columns:
            df[col] = df[col].map(clean_team)
    df.to_csv(d / "throws.csv", index=False)

    a, b = args.teams
    roster = {str(i + 1): {"name": f"{a}-{'ABC'[i]}", "team": a} for i in range(3)}
    roster.update({str(i + 4): {"name": f"{b}-{'ABC'[i]}", "team": b} for i in range(3)})
    g = args.game
    cfg = {
        "name": args.title or f"{a} vs {b}",
        "video": f"{REL}/{g}/video.mp4",
        "events": f"{REL}/{g}/throws.csv",
        "gallery_dir": f"{REL}/{g}/gallery",
        "court_file": f"{REL}/{g}/court.json",
        "labels": f"{REL}/{g}/labels.csv",
        "predictions": f"{REL}/{g}/production_predictions.json",
        "pose_model": "yolov8m-pose.pt",
        "thrower_model": "../Model Weights/best.pt",
        "half2_start": args.half2,
        "roster": roster,
    }
    (d / "game.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"{g}: {len(df)} throws -> {d}")
    print(f"  next: put the match video in {d} and set \"video\" in game.json to its name")


if __name__ == "__main__":
    main()
