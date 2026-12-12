"""Audit selected public review scores in pinned Paper Copilot conference lists."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

# sha256 and the OpenReview forum IDs of selected works. No reviewer identities collected.
DATA = {
    "iclr2024": ("88e6503079a92012b0aa2f84ecbb02c8ccbaebe61a7a7a0e707b30401894d6c8",
                 ["uNrFpDPMyo", "NG7sS51zVF"]),
    "nips2023": ("4c4aba0c7b3b5a85a0f9fdd41ecd9f7266b5f602ff15fc667c99de8dc5fd1856",
                 ["OUIFPHEgJU"]),
    "nips2024": ("5259cb9d238767318e648d8d7b35fca350d9383ff6edd5f76701b4a4389bf37a",
                 ["mp8u2Pcmqz", "tVConYid20", "wmO7z57wNK"]),
}


def score(row):
    values = [int(v) for v in row["rating"].split(";") if v]
    if not values or not all(1 <= v <= 10 for v in values):
        raise ValueError(f"Invalid score in {row['id']}")
    return Fraction(sum(values), len(values))


def compare(rows, key):
    row, = (x for x in rows if x["id"] == key)
    eligible = [r for r in rows if r["track"] == row["track"]
                and r["status"] in ("Spotlight", "Oral", "Poster") and r.get("rating")]
    if len(set(r["id"] for r in eligible)) != len(eligible) or row not in eligible:
        raise ValueError("duplicate forum IDs or missing comparison paper")
    avg = score(row)
    ge = sum(score(r) >= avg for r in eligible)
    return dict(title=row["title"], forum=key, track=row["track"], status=row["status"],
                ratings=[int(v) for v in row["rating"].split(";")], mean=round(float(avg), 4),
                rated_accepted=len(eligible), at_least_as_high=ge, share_pct=round(100*ge/len(eligible), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="contains iclr2024.json, nips2023.json, nips2024.json")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    output = {}
    for name, (digest, ids) in DATA.items():
        raw = (args.directory / (name + ".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            parser.error(f"Unexpected input for {name}")
        entries = json.loads(raw)
        output[name] = [compare(entries, key) for key in ids]
        for row in output[name]:
            print(name, row["forum"], row["ratings"], row["mean"], row["at_least_as_high"],
                  "/", row["rated_accepted"], row["share_pct"], "%")
    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
