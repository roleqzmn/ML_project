import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--speaker", required=True, help="source_stratum of a not-allowed speaker, e.g. team/kacper")
    args = parser.parse_args()

    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)

    moved = 0
    for row in rows:
        if row["label"] == "0" and row["source_stratum"] == args.speaker:
            row["split"] = "test"
            moved += 1
    if not moved:
        raise ValueError(f"No not-allowed rows with source_stratum {args.speaker}")

    output = args.csv.with_name(f"manifest_without_{args.speaker.split('/')[-1]}.csv")
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Moved {moved} chunks to test: {output}")


if __name__ == "__main__":
    main()
