"""
One-off: turn the upstream detector's throw files into one POC game folder each.

For every game it writes
    games/<game>/original/<file as received>   untouched copy
    games/<game>/throws.csv                    cleaned copy the pipeline reads
    games/<game>/game.json                     production-style config
and, for the two ISR v CHN sample clips, labels.csv carried over from the
full-match labels (same broadcast, same clock, same throws).

Cleaning (everything else is passed through untouched):
    * times written as "25:26:00" (an Excel mm:ss -> h:mm:ss artefact in the
      ISR v CAN file, rows 111 on) become "25:26"
    * the Windows path pasted into the team columns of the CHI-ISR sample
      file is removed
    * xlsx -> csv

    python3 tracking_poc/games/import_games.py --src ~/Downloads
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import shutil

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
REL = "../tracking_poc/games"   # config paths resolve against goalball-thrower-id/

GAMES = {
    "tur_isr": dict(
        file="TUR_ISR_5_4_Throws_data_predicted.csv",
        name="TUR vs ISR 5-4", teams=("ISR", "TUR"), half2_start="28:00"),
    "isr_can": dict(
        file="ISR CAN 5-1_Throws_data_predicted.csv",
        name="ISR vs CAN 5-1", teams=("ISR", "CAN"), half2_start="23:00"),
    "isr_spa": dict(
        file="ISR8_SPA3_Throws_data_predicted.xlsx",
        name="ISR vs SPA 8-3", teams=("ISR", "SPA"), half2_start=None),
    "chn_isr_sample": dict(
        file="CHI - ISR sample vid_Throws_data_predicted.xlsx",
        name="ISR vs CHN - 5 min sample clip", teams=("ISR", "CHN"), half2_start=None,
        reuse_isr_chn=True),
    "chn_isr_sample_nocrowd": dict(
        file="chi - isr sample without crowd noise_Throws_data_predicted.xlsx",
        name="ISR vs CHN - 5 min sample clip, crowd noise removed", teams=("ISR", "CHN"),
        half2_start=None, reuse_isr_chn=True),
}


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(pathlib.Path.home() / "Downloads"))
    args = ap.parse_args()
    src = pathlib.Path(args.src).expanduser()

    full_labels = {}
    lab = PROJECT / "goalball-thrower-id" / "labels_isr_chn.csv"
    for r in csv.DictReader(open(lab)):
        full_labels[r["start_time"]] = r

    for game, g in GAMES.items():
        d = HERE / game
        (d / "original").mkdir(parents=True, exist_ok=True)
        f = src / g["file"]
        shutil.copy2(f, d / "original" / f.name)
        df = (pd.read_csv(f, dtype=str, keep_default_na=False) if f.suffix == ".csv"
              else pd.read_excel(f, dtype=str).fillna(""))
        df["Start Time (mm:ss)"] = df["Start Time (mm:ss)"].map(clean_time)
        for col in ("Throwing Team", "Defending Team"):
            df[col] = df[col].map(clean_team)
        df.to_csv(d / "throws.csv", index=False)

        a, b = g["teams"]
        roster = {str(i + 1): {"name": f"{a}-{'ABC'[i]}", "team": a} for i in range(3)}
        roster.update({str(i + 4): {"name": f"{b}-{'ABC'[i]}", "team": b} for i in range(3)})
        cfg = {
            "name": g["name"],
            "video": f"{REL}/{game}/video.mp4",
            "events": f"{REL}/{game}/throws.csv",
            "gallery_dir": f"{REL}/{game}/gallery",
            "court_file": f"{REL}/{game}/court.json",
            "labels": f"{REL}/{game}/labels.csv",
            "predictions": f"{REL}/{game}/production_predictions.json",
            "pose_model": "yolov8m-pose.pt",
            "thrower_model": "../Model Weights/best.pt",
            "half2_start": g["half2_start"],
            "roster": roster,
        }
        if g.get("reuse_isr_chn"):
            # same broadcast camera as the full ISR v CHN match: reuse its
            # court corners and its first-half home zones
            cfg["gallery_dir"] = "gallery_isr_chn"
            cfg["court_file"] = "court_isr_chn.json"
            cfg["roster"] = {"1": {"name": "ISR-A", "team": "ISR"}, "2": {"name": "ISR-B", "team": "ISR"},
                             "3": {"name": "ISR-C", "team": "ISR"}, "4": {"name": "CHN-A", "team": "CHN"},
                             "5": {"name": "CHN-B", "team": "CHN"}, "6": {"name": "CHN-C", "team": "CHN"}}
            rows = []
            for _, r in df.iterrows():
                src_row = full_labels.get(r["Start Time (mm:ss)"])
                if src_row:
                    rows.append({**src_row, "throw_id": f"throw_{r['Throw Number']}"})
            with open(d / "labels.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(next(iter(full_labels.values())).keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"  {game}: {len(rows)}/{len(df)} labels carried over from the full match")
        (d / "game.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"{game}: {len(df)} throws -> {d}")


if __name__ == "__main__":
    main()
