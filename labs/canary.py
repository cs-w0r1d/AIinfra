"""Delayed labels, paired device bootstrap and a simulated three-way release gate."""
import argparse
import json
import math
from pathlib import Path
import random
import sqlite3
from statistics import fmean


FLEET = {"current": 144, "legacy": 48}
ROWS = 20
AFFECTED = 20
MIN_DEVICES = 30
HARM = 0.01
STABLE = "model-a/features-1/threshold-0.5"
CANDIDATE = "model-b/features-2/threshold-0.5"
PATCH = "model-c/features-3/threshold-0.5"


def populate(db, seed):
    db.executescript("""
        CREATE TABLE predictions(
            cohort TEXT, segment TEXT, device INTEGER, t INTEGER,
            base REAL, candidate REAL, PRIMARY KEY(cohort,device,t));
        CREATE TABLE labels(
            cohort TEXT, device INTEGER, t INTEGER, ready INTEGER, y INTEGER,
            PRIMARY KEY(cohort,device,t));
        CREATE TABLE route(id INTEGER PRIMARY KEY, bundle TEXT, percent INTEGER);
    """)
    db.execute("INSERT INTO route VALUES(1,?,5)", (CANDIDATE,))
    rng = random.Random(seed)
    for cohort in ("offline", "canary", "patched"):
        device = 0
        for group, count in FLEET.items():
            for local_index in range(count):
                high = rng.random() < 0.5
                # A persistent version mismatch affects a subset of old devices.
                incompatible = local_index < AFFECTED
                broken = cohort == "canary" and group == "legacy" and incompatible
                candidate = 0.34 if broken else 0.90
                for t in range(ROWS):
                    p, q = (0.70, candidate) if high else (0.30, 1 - candidate)
                    y = int(rng.random() < (0.90 if high else 0.10))
                    lag = 72 if group == "legacy" else 0
                    db.execute("INSERT INTO predictions VALUES(?,?,?,?,?,?)",
                               (cohort, group, device, t, p, q))
                    db.execute("INSERT INTO labels VALUES(?,?,?,?,?)",
                               (cohort, device, t, t + 1 + lag, y))
                device += 1


def interval(strata, draws, seed):
    """Resample fixed-size strata independently. Inputs are already paired differences."""
    rng = random.Random(seed)
    n = sum(len(group) for group in strata)
    estimates = sorted(sum(sum(rng.choices(group, k=len(group))) for group in strata) / n
                       for _ in range(draws))
    return [estimates[math.ceil(q * draws) - 1] for q in (0.025, 0.975)]


def stats(strata, draws, seed):
    # Each element of strata is a list of devices, each with ROWS pairs of losses.
    by_row, by_device = [], []
    base, trial = [], []
    for devices in strata:
        row_delta, dev_delta = [], []
        for pairs in devices:
            assert len(pairs) == ROWS
            diffs = [b - a for a, b in pairs]
            dev_delta.append(fmean(diffs))
            row_delta.extend(diffs)
            for a, b in pairs:
                base.append(a)
                trial.append(b)
        by_row.append(row_delta)
        by_device.append(dev_delta)
    if not base:
        return None
    return {"devices": sum(map(len, by_device)), "rows": len(base),
            "base_brier": fmean(base), "candidate_brier": fmean(trial),
            "delta": fmean(trial) - fmean(base),
            "device_ci": interval(by_device, draws, seed),
            "row_ci": interval(by_row, draws, seed + 1)}


def gate(summary):
    groups = list(summary["groups"].values())
    if any(g and g["devices"] >= MIN_DEVICES and g["device_ci"][0] > HARM for g in groups):
        return "ROLLBACK", "segment_harm"
    if any(g is None or g["devices"] < MIN_DEVICES for g in groups):
        return "HOLD", "insufficient_devices"
    overall = summary["overall"]["device_ci"]
    if overall[0] > HARM:
        return "ROLLBACK", "material_harm"
    if (summary["coverage"] == 1 and overall[1] < 0
            and all(g["device_ci"][1] <= HARM for g in groups)):
        return "PROMOTE", "benefit_and_guardrails"
    return "HOLD", "uncertain_or_incomplete"


def assess(db, cohort, hour, draws, seed):
    groups = {name: {} for name in FLEET}
    matched = 0
    # Keep every prediction in the denominator, even if its label is not mature.
    for group, device, a, b, y in db.execute("""
        SELECT p.segment,p.device,p.base,p.candidate,l.y FROM predictions p
        LEFT JOIN labels l ON p.cohort=l.cohort AND p.device=l.device
              AND p.t=l.t AND l.ready <= ?
        WHERE p.cohort=? ORDER BY p.device,p.t
    """, (hour, cohort)):
        pairs = groups[group].setdefault(device, [])
        if y is not None:
            matched += 1
            pairs.append(((a - y)**2, (b - y)**2))
    eligible = {g: [pairs for pairs in group.values() if len(pairs) == ROWS]
                for g, group in groups.items()}
    assert all(len(groups[g]) == FLEET[g] for g in FLEET)
    expected = sum(FLEET.values()) * ROWS
    summary = {"cohort": cohort, "hour": hour, "labels": matched, "coverage": matched / expected,
               "groups": {g: stats([v], draws, seed) for g, v in eligible.items()},
               "overall": stats([v for v in eligible.values() if v], draws, seed)}
    summary["decision"], summary["reason"] = gate(summary)
    return summary


def apply(db, summary, expected):
    """Simulated control-plane operation, guarded against stale release decisions."""
    current = db.execute("SELECT bundle,percent FROM route WHERE id=1").fetchone()
    if current != (expected, 5):
        raise RuntimeError("stale decision")
    switch = {"ROLLBACK": (STABLE, 0), "HOLD": current, "PROMOTE": (expected, 25)}
    target = switch[summary["decision"]]
    with db:
        changed = db.execute("UPDATE route SET bundle=?,percent=? WHERE id=1 AND bundle=? AND percent=5",
                             (*target, expected))
        if changed.rowcount != 1:
            raise RuntimeError("stale decision")
    observed = db.execute("SELECT bundle,percent FROM route WHERE id=1").fetchone()
    assert observed == target
    summary["route"] = {"bundle": observed[0], "candidate_percent": observed[1]}


def run(seed, draws):
    db = sqlite3.connect(":memory:")
    try:
        populate(db, seed)
        offline = assess(db, "offline", 96, draws, seed)
        early = assess(db, "canary", 24, draws, seed)
        apply(db, early, CANDIDATE)
        mature = assess(db, "canary", 96, draws, seed)
        apply(db, mature, CANDIDATE)
        # Separate simulated release, fresh observations after correcting the mismatch.
        db.execute("UPDATE route SET bundle=?,percent=5 WHERE id=1", (PATCH,))
        fixed = assess(db, "patched", 96, draws, seed)
        try:
            apply(db, mature, CANDIDATE)
        except RuntimeError as exc:
            assert str(exc) == "stale decision"
        else:
            raise AssertionError("late rollback should not affect the new release")
        apply(db, fixed, PATCH)
        assert early["decision"] == "HOLD" and early["groups"]["legacy"] is None
        assert early["coverage"] == 0.75 and mature["coverage"] == 1
        assert early["groups"]["current"] == mature["groups"]["current"]
        if (seed, draws) == (17, 2000):
            assert [offline["decision"], mature["decision"], fixed["decision"]] == [
                "PROMOTE", "ROLLBACK", "PROMOTE"]
            assert mature["overall"]["row_ci"][1] < 0
            assert mature["overall"]["device_ci"][0] < 0 < mature["overall"]["device_ci"][1]
            assert mature["groups"]["legacy"]["device_ci"][0] > HARM
            assert mature["route"] == {"bundle": STABLE, "candidate_percent": 0}
        return {"seed": seed, "bootstrap_draws": draws, "harm_margin": HARM,
                "min_complete_devices": MIN_DEVICES, "devices": FLEET, "rows_per_device": ROWS,
                "affected_legacy": AFFECTED, "stale_decision_rejected": True,
                "offline": offline, "early": early, "mature": mature, "patched": fixed}
    finally:
        db.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    if args.draws < 200 or not __debug__:
        ap.error("run at least 200 bootstrap draws and keep assertions enabled")
    report = run(args.seed, args.draws)
    for key in ("offline", "early", "mature", "patched"):
        s = report[key]
        data = s["overall"]
        print(f"{key:8s} {s['decision']:9s} coverage={s['coverage']:.0%} "
              f"delta={data['delta']:+.5f} row={data['row_ci']} device={data['device_ci']}")
    if args.json:
        args.json.parent.mkdir(exist_ok=True, parents=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
