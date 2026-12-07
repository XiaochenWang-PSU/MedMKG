#!/usr/bin/env python3
"""Step 2: collect the LLM answers into one file.

Reads every sSTUDY_extracted.txt written by step 1, takes the lines between
***start*** and ***end***, and keeps (CUI, relation) pairs whose relation is
Positive, Negative or Uncertain.

Output: a JSON file {"sSTUDY": [["C0018800", "Positive"], ...], ...}.
Reports whose answer has no valid pair are left out.

Example:
  python step2_collect_extractions.py --extracted-dir work/extracted \
      --out work/image_concepts.json
"""

import argparse
import json
import os
import re
from collections import Counter

RELATIONS = {"Positive", "Negative", "Uncertain"}


def parse_line(line: str):
    """Parse one answer line such as "(C0018800, Positive)".

    Returns (cui, relation) or (None, None).
    """
    if "Neutral" in line:
        return None, None
    parts = re.split(r"[ ,:()]+", line.strip())
    if len(parts) < 2:
        return None, None
    if not parts[0]:  # line started with "("
        if len(parts) < 3:
            return None, None
        concept, relation = parts[1].strip(), parts[2].strip()
    else:
        concept, relation = parts[0].strip(), parts[1].strip()
    if relation in RELATIONS:
        return concept, relation
    return None, None


def parse_answer(text: str):
    start, end = text.find("***start***"), text.find("***end***")
    if start == -1 or end == -1:
        return None, 0
    pairs, malformed = [], 0
    for line in text[start + len("***start***"):end].strip().split("\n"):
        concept, relation = parse_line(line)
        if concept:
            pairs.append([concept, relation])
        else:
            malformed += 1
    return pairs, malformed


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extracted-dir", required=True, help="Output folder of step 1")
    ap.add_argument("--out", required=True, help="JSON file to write")
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.extracted_dir) if f.endswith("_extracted.txt"))
    results, relation_count, malformed_total, no_block = {}, Counter(), 0, 0
    for name in files:
        with open(os.path.join(args.extracted_dir, name), "r") as f:
            pairs, malformed = parse_answer(f.read())
        malformed_total += malformed
        if pairs is None:
            no_block += 1
            continue
        if pairs:
            results[name.split("_")[0]] = pairs  # "s50000028"
            relation_count.update(r for _, r in pairs)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f)

    concepts = {c for pairs in results.values() for c, _ in pairs}
    print(f"{len(files)} answers read; {len(results)} reports with concepts "
          f"({no_block} without a ***start***/***end*** block)")
    print(f"{len(concepts)} unique concepts; relations: {dict(relation_count)}; "
          f"{malformed_total} lines skipped")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
