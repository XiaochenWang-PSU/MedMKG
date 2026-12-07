#!/usr/bin/env python3
"""Step 0: select representative MIMIC-CXR reports.

Keeps only the FINDINGS and IMPRESSION sections of every report, encodes them
with the MedCSP-CLIP text encoder, clusters the embeddings with DBSCAN, and
keeps the report closest to each cluster centroid. This removes reports that
say almost the same thing and would add redundant edges to the graph.

Output: <out-dir>/pXX/pSUBJECT/sSTUDY.txt (FINDINGS + IMPRESSION only).

Example:
  python step0_select_reports.py \
      --reports-dir /path/to/physionet.org/files/mimic-cxr/2.0.0/files \
      --out-dir work/prefiltered_reports
"""

import argparse
import os
import re

import numpy as np
import torch
from open_clip import create_model_from_pretrained, get_tokenizer
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from tqdm import tqdm

FINDINGS = re.compile(r"(?:FINDINGS:)(.*?)(?=\n[A-Z ]+:|\Z)", re.DOTALL)
IMPRESSION = re.compile(r"(?:IMPRESSION:)(.*?)(?=\n[A-Z ]+:|\Z)", re.DOTALL)


def findings_and_impression(report_text: str) -> str:
    """Return the FINDINGS and IMPRESSION sections of a report."""
    parts = []
    m = FINDINGS.search(report_text)
    if m:
        parts.append("FINDINGS:" + m.group(1).strip())
    m = IMPRESSION.search(report_text)
    if m:
        parts.append("IMPRESSION:" + m.group(1).strip())
    return "\n\n".join(parts)


def find_reports(root):
    paths = []
    for dirpath, _, files in os.walk(root):
        paths.extend(os.path.join(dirpath, f) for f in files if f.endswith(".txt"))
    return sorted(paths)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports-dir", required=True,
                    help="MIMIC-CXR report folder: .../mimic-cxr/2.0.0/files")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="hf-hub:xcwangpsu/MedCSP_clip",
                    help="open_clip model used to encode the reports")
    ap.add_argument("--eps", type=float, default=1.2, help="DBSCAN eps")
    ap.add_argument("--min-samples", type=int, default=1, help="DBSCAN min_samples")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="Use only the first N reports (testing)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = create_model_from_pretrained(args.model)
    tokenizer = get_tokenizer(args.model)
    model.to(device).eval()

    report_paths = find_reports(args.reports_dir)
    if args.limit:
        report_paths = report_paths[: args.limit]
    print(f"{len(report_paths)} reports found under {args.reports_dir}")

    kept_paths, texts, embeddings = [], [], []
    for i in tqdm(range(0, len(report_paths), args.batch_size), desc="Encoding reports"):
        batch_paths, batch_texts = [], []
        for path in report_paths[i:i + args.batch_size]:
            try:
                with open(path, "r") as f:
                    batch_texts.append(findings_and_impression(f.read()).strip())
                batch_paths.append(path)
            except OSError as e:
                print(f"Skipping {path}: {e}")
        if not batch_texts:
            continue
        with torch.no_grad():
            tokens = tokenizer(batch_texts).to(device)
            embeddings.append(model.encode_text(tokens).cpu().numpy())
        kept_paths.extend(batch_paths)
        texts.extend(batch_texts)
    embeddings = np.vstack(embeddings)

    labels = DBSCAN(eps=args.eps, min_samples=args.min_samples).fit_predict(embeddings)
    clusters = {}
    for idx, label in enumerate(labels):
        if label != -1:  # -1 is DBSCAN noise
            clusters.setdefault(label, []).append(idx)
    print(f"{len(clusters)} clusters, {int(np.sum(labels == -1))} noise points")

    written = 0
    for indices in clusters.values():
        centroid = embeddings[indices].mean(axis=0, keepdims=True)
        distances = cdist(embeddings[indices], centroid, metric="euclidean").ravel()
        best = indices[int(np.argmin(distances))]
        rel = os.path.join(*kept_paths[best].split(os.sep)[-3:])  # pXX/pSUBJECT/sSTUDY.txt
        out_path = os.path.join(args.out_dir, rel)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8", errors="ignore") as f:
            f.write(texts[best])
        written += 1
    print(f"Wrote {written} representative reports to {args.out_dir}")


if __name__ == "__main__":
    main()
