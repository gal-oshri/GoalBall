"""
Stage 3 - score every arm against the hand labels and the production run.

Paired comparisons use an exact McNemar test on the throws where two arms
disagree; differences of a few throws are reported as unresolved, matching
the standard set in goalball-thrower-id/docs/RESULTS.md.

Always writes out/answers_<tag>.csv: one row per throw, every arm's answer
(and the label when there is one), so a game with no labels can still be
inspected throw by throw.

    python3 tracking_poc/compare.py --tag v1                 # original ISR v CHN
    python3 tracking_poc/compare.py --game tur_isr           # a game folder
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from math import comb

from common import PKG, add_game_arg, load_game


def mcnemar(a_right, b_right):
    b = sum(1 for x, y in zip(a_right, b_right) if x and not y)
    c = sum(1 for x, y in zip(a_right, b_right) if y and not x)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return b, c, min(1.0, p)


def load_production(game):
    """Production's answers: a fresh re-run in out/ first, then the config's predictions file."""
    for src in (game["out"] / "production_rerun.json", pathlib.Path(game["cfg"].predictions)):
        if src.exists():
            print(f"production predictions from {src}")
            return {p["throw_id"]: p.get("thrower_id") for p in json.loads(src.read_text())}
    print("production predictions: none found (run predict_throwers.py, see games/README.md) "
          "- production and the votes are left out")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="default")
    add_game_arg(ap)
    args = ap.parse_args()
    game = load_game(args.game)
    out = game["out"]
    roster = game["roster"]
    labels = {tid: int(r["thrower_player_id"]) for tid, r in game["labels"].items()
              if str(r.get("thrower_player_id", "")).strip().isdigit()}
    prod = load_production(game)
    poc = {r["throw_id"]: r for r in
           json.loads((out / f"poc_predictions_{args.tag}.json").read_text())}

    arms = {}
    if prod is not None:
        arms["production (current)"] = lambda t: prod.get(t)
    for k in ("position", "release_hungarian", "slot", "ocsort", "bytetrack"):
        if any(k in r for r in poc.values()):
            arms[f"poc {k}"] = (lambda kk: lambda t: poc[t].get(kk))(k)

    if prod is not None:
        arms["hybrid slot|production"] = lambda t: (poc[t]["slot"] if poc[t]["slot_how"] == "detector"
                                                    else prod.get(t))
        # pre-registered (not tuned): trust the slot only when its track was
        # actually observed in >= 70% of the window
        arms["hybrid slot(integrity>=.7)|prod"] = lambda t: (
            poc[t]["slot"] if poc[t]["slot_how"] == "detector" and poc[t].get("slot_integrity", 0) >= 0.7
            else prod.get(t))

        def vote(t):
            ballots = [prod.get(t), poc[t].get("slot"), poc[t].get("ocsort"), poc[t].get("bytetrack")]
            ballots = [b for b in ballots if b is not None]
            if not ballots:
                return None
            counts = {b: ballots.count(b) for b in ballots}
            top = max(counts.values())
            winners = [b for b, c in counts.items() if c == top]
            return prod.get(t) if prod.get(t) in winners else winners[0]
        if "ocsort" in next(iter(poc.values())):
            arms["vote prod+slot+oc+bt"] = vote

        def vote3(t):
            # 3-way majority; on a 3-way split production's answer stands
            b = [prod.get(t), poc[t].get("release_hungarian"), poc[t].get("ocsort")]
            for x in b[1:]:
                if x is not None and b.count(x) >= 2:
                    return x
            return prod.get(t) if prod.get(t) is not None else next((x for x in b if x is not None), None)
        if "release_hungarian" in next(iter(poc.values())):
            arms["vote prod+relhung+oc"] = vote3

    name = lambda p: roster.get(int(p), {}).get("name", "") if p is not None else ""
    team = lambda p: roster.get(int(p), {}).get("team") if p is not None else None

    # ---- per-throw table, always
    ids_all = list(poc)
    out.mkdir(parents=True, exist_ok=True)
    table = out / f"answers_{args.tag}.csv"
    with open(table, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["throw_id", "start", "half", "label"] + list(arms))
        for t in ids_all:
            w.writerow([t, poc[t]["start"], poc[t]["half"], name(labels.get(t))]
                       + [name(f(t)) for f in arms.values()])
    print(f"per-throw answers -> {table}")

    ids = [t for t in labels if t in poc]
    if not ids:
        print(f"\nno labelled throws for this game ({len(poc)} throws predicted).")
        print("Agreement between arms instead (no accuracy without labels):")
        names = list(arms)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                same = sum(1 for t in ids_all if arms[a](t) is not None and arms[a](t) == arms[b](t))
                print(f"  {a:32s} = {b:32s} {100 * same / len(ids_all):5.1f}%")
        print("\nLabel throws with goalball-thrower-id/scripts/label_throwers.py to get accuracy.")
        return

    print(f"{len(ids)} labelled throws scored\n")
    print(f"{'arm':32s} {'thrower':>14s} {'team':>8s} {'half1':>7s} {'half2':>7s}")
    right = {}
    for nm, f in arms.items():
        r = [f(t) is not None and int(f(t)) == labels[t] for t in ids]
        tm = [team(f(t)) == team(labels[t]) for t in ids]
        h1 = [x for x, t in zip(r, ids) if poc[t]["half"] == 1]
        h2 = [x for x, t in zip(r, ids) if poc[t]["half"] == 2]
        right[nm] = r
        print(f"{nm:32s} {sum(r):3d}/{len(r)} {100 * sum(r) / len(r):5.1f}% "
              f"{100 * sum(tm) / len(tm):6.1f}% "
              f"{(f'{100 * sum(h1) / len(h1):6.1f}%') if h1 else '     -'} "
              f"{(f'{100 * sum(h2) / len(h2):6.1f}%') if h2 else '     -'}")

    if prod is not None:
        print("\npaired vs production (McNemar exact):  arm-only-right / prod-only-right / p")
        base = right["production (current)"]
        for nm, r in right.items():
            if nm.startswith("production"):
                continue
            b, c, p = mcnemar(r, base)
            print(f"  {nm:32s} {b:3d} / {c:3d}   p={p:.3f}")
    if "poc slot" in right and "poc position" in right:
        b, c, p = mcnemar(right["poc slot"], right["poc position"])
        print(f"\nslot vs position on the SAME detections: {b} / {c}   p={p:.3f}")

    det = [t for t in ids if poc[t]["slot_how"] == "detector"]
    oth = [t for t in ids if poc[t]["slot_how"] != "detector"]
    for nm, sub in (("detector-located", det), ("fallback", oth)):
        if not sub:
            continue
        for arm in ("production (current)", "poc position", "poc slot"):
            if arm not in arms:
                continue
            r = [arms[arm](t) is not None and int(arms[arm](t)) == labels[t] for t in sub]
            print(f"  {nm:17s} n={len(sub):3d}  {arm:22s} {100 * sum(r) / len(r):5.1f}%")


if __name__ == "__main__":
    main()
