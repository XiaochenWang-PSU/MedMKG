#!/usr/bin/env python3
"""Step 4: pick one chest X-ray per report and write image_mapping.csv.

A study (report) can have several images (AP, PA, lateral, ...). To avoid
near-duplicate edges, each report is linked to one image: the first AP image
of the study, otherwise the first PA image, otherwise a random image.

Output: image_mapping.csv with IID, Image_Path, where Image_Path is relative
to the folder that holds the PhysioNet download, e.g.
physionet.org/files/mimic-cxr-jpg/2.0.0/files/p10/p10000032/s50414267/<dicom_id>.jpg

Example:
  python step4_image_mapping.py --image-ids work/graph/image_ids.csv \
      --metadata /path/to/physionet.org/files/mimic-cxr-jpg/2.0.0/mimic-cxr-2.0.0-metadata.csv.gz \
      --out work/graph/image_mapping.csv
"""

import argparse
import csv
import gzip
import random
from collections import defaultdict

PREFIX = "physionet.org/files/mimic-cxr-jpg/{version}/files"


def read_metadata(path):
    opener = gzip.open if path.endswith(".gz") else open
    by_study = defaultdict(list)
    with opener(path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            by_study[row["study_id"]].append(row)
    return by_study


def pick_image(rows, rng):
    for view in ("AP", "PA"):
        for row in rows:
            if row["ViewPosition"] == view:
                return row
    return rng.choice(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-ids", required=True, help="image_ids.csv written by step 3")
    ap.add_argument("--metadata", required=True,
                    help="mimic-cxr-2.0.0-metadata.csv(.gz) from MIMIC-CXR-JPG")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="2.0.0", help="MIMIC-CXR-JPG version in the paths")
    ap.add_argument("--seed", type=int, default=42,
                    help="Seed for studies with neither an AP nor a PA image")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    by_study = read_metadata(args.metadata)
    prefix = PREFIX.format(version=args.version)

    written, missing, views = 0, 0, defaultdict(int)
    with open(args.image_ids, newline="") as f_in, open(args.out, "w", newline="") as f_out:
        writer = csv.writer(f_out)
        writer.writerow(["IID", "Image_Path"])
        for row in csv.DictReader(f_in):
            study_id = row["Study"][1:]
            rows = by_study.get(study_id)
            if not rows:
                missing += 1
                continue
            chosen = pick_image(rows, rng)
            views[chosen["ViewPosition"] or "unknown"] += 1
            subject = f"p{chosen['subject_id']}"
            path = f"{prefix}/{subject[:3]}/{subject}/s{chosen['study_id']}/{chosen['dicom_id']}.jpg"
            writer.writerow([row["IID"], path])
            written += 1
    print(f"Wrote {written} images to {args.out} (views: {dict(views)}); "
          f"{missing} studies not found in the metadata")


if __name__ == "__main__":
    main()
