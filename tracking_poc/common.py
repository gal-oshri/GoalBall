"""
Shared plumbing for the tracking POC.

Reuses the production package (goalball-thrower-id/goalball) for everything
that is already measured and trusted: config, court homography, throws CSV,
labels, gallery home zones. Nothing in the production package is modified.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
PROJECT = ROOT.parent
PKG = PROJECT / "goalball-thrower-id"
sys.path.insert(0, str(PKG))

from goalball import config as gcfg          # noqa: E402
from goalball import court as gcourt         # noqa: E402
from goalball import events as gevents       # noqa: E402
from goalball import labels as glabels       # noqa: E402

CACHE = ROOT / "cache"
OUT = ROOT / "out"

# Goalball court: 9 m wide, 18 m long. Court.to_plane gives (u, v) in 0..1.
COURT_W_M = 9.0
COURT_L_M = 18.0


GAMES = ROOT / "games"
DEFAULT_CONFIG = PKG / "config" / "paralympics24_isr_chn.json"


def add_game_arg(parser):
    parser.add_argument("--game", default=None,
                        help="folder name under tracking_poc/games/ (default: the "
                             "original ISR v CHN match)")


def game_dirs(game_name):
    """(cache, out) folders. The original match keeps tracking_poc/cache|out."""
    if not game_name:
        return CACHE, OUT
    d = GAMES / game_name
    return d / "cache", d / "out"


def load_game(game_name: str = None):
    """Config, court, throws, labels, roster and per-half home zones."""
    if game_name:
        config_path = GAMES / game_name / "game.json"
        if not config_path.exists():
            have = sorted(p.name for p in GAMES.iterdir() if (p / "game.json").exists())
            raise SystemExit(f"no game '{game_name}'. Games: {', '.join(have)}")
    else:
        config_path = DEFAULT_CONFIG
    cfg = gcfg.load(str(config_path))
    video_file = pathlib.Path(cfg.video)
    if not video_file.exists():
        # accept any single video dropped into the game folder
        vids = [p for p in video_file.parent.glob("*")
                if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".avi")]
        if len(vids) == 1:
            cfg.video = str(vids[0])
        else:
            raise SystemExit(f"video not found: {video_file}\n  put the match video in "
                             f"{video_file.parent} (any name, or video.mp4)")
    court_path = pathlib.Path(cfg.court_file)
    if not court_path.exists():
        raise SystemExit(f"court corners missing: {court_path}\n  run once, from goalball-thrower-id/:\n"
                         f"    python3 scripts/set_court.py --config {config_path}")
    manifest_path = pathlib.Path(cfg.gallery_dir) / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"home zones missing: {manifest_path}\n  run once, from goalball-thrower-id/:\n"
                         f"    python3 scripts/build_gallery.py --config {config_path} --half 1")
    court = gcourt.load(cfg.court_file, required=True)
    import cv2
    cap = cv2.VideoCapture(cfg.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    throws = gevents.load(cfg.events, fps)
    labels = glabels.load(cfg.labels, quiet=True) if cfg.labels else {}

    manifest = json.loads(manifest_path.read_text())
    roster = {int(k): v for k, v in (manifest.get("player_config") or cfg.roster).items()}
    zones = {int(h): {int(p): tuple(xy) for p, xy in players.items()}
             for h, players in manifest["home_zones_by_half"].items()}
    if cfg.half2_start:
        half2 = int(round(gevents.mmss_to_seconds(cfg.half2_start) * fps))
    else:
        half2 = 10 ** 9          # single-half video: every throw is half 1
    cache, out = game_dirs(game_name)
    return dict(cfg=cfg, court=court, fps=fps, width=width, height=height,
                throws=throws, labels=labels, roster=roster, zones=zones,
                half2_frame=half2, name=game_name or "isr_chn", cache=cache, out=out,
                config_path=str(config_path))


def half_of(frame: int, game) -> int:
    return 2 if frame >= game["half2_frame"] else 1


def to_metres(court, x_norm: float, y_norm: float) -> np.ndarray:
    u, v = court.to_plane(x_norm, y_norm)
    return np.array([u * COURT_W_M, v * COURT_L_M], dtype=float)


def zones_metres(game, half: int) -> dict:
    return {pid: to_metres(game["court"], *xy) for pid, xy in game["zones"][half].items()}


def team_ends(game, half: int) -> dict:
    """{team: 'top'|'bottom'} from the measured home zones of that half."""
    zm = zones_metres(game, half)
    by_team = {}
    for pid, p in zm.items():
        by_team.setdefault(game["roster"][pid]["team"], []).append(p[1])
    means = {t: float(np.mean(v)) for t, v in by_team.items()}
    top = min(means, key=means.get)
    return {t: ("top" if t == top else "bottom") for t in means}
