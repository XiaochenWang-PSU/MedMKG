#!/usr/bin/env python3
"""Step 3: build the multimodal knowledge graph.

1. Semantic-type filtering: drop concepts whose UMLS semantic types are too
   abstract to be useful (list below, see the paper appendix).
2. Neighbor-aware filtering (NaF): score every image by how rare its
   (concept, relation) neighbors are, then add images in descending score
   order until every remaining concept is covered by at least one image.
3. Cross-modal edges: (image, POSITIVE/NEGATIVE/UNCERTAIN, concept) for the
   selected images.
4. Intra-modal edges: UMLS MRREL relations (RELA) between the remaining concepts.
5. Cleaning: remove self-loops, duplicates, and edges whose concept has no
   usable English name; add Head_Name / Tail_Name.

Outputs in --out-dir:
  MedMKG.csv      Head, Relation, Tail, Head_Name, Tail_Name
  image_ids.csv   IID, Study (all reports with concepts; input of step 4)

Example:
  python step3_build_graph.py --image-concepts work/image_concepts.json \
      --umls-db work/umls.db --out-dir work/graph
"""

import argparse
import csv
import json
import os
import sqlite3
from collections import defaultdict

# Semantic types that are not kept (paper appendix D.2).
DISALLOWED_SEMANTIC_TYPES = {
    "Occupation or Discipline", "Biomedical Occupation or Discipline", "Organization",
    "Health Care Related Organization", "Professional Society", "Self-help or Relief Organization",
    "Group Attribute", "Group", "Professional or Occupational Group", "Population Group",
    "Family Group", "Age Group", "Patient or Disabled Group", "Intellectual Product",
    "Classification", "Regulation or Law", "Language", "Geographic Area", "Conceptual Entity",
    "Idea or Concept", "Temporal Concept", "Qualitative Concept", "Quantitative Concept",
    "Functional Concept", "Body System",
}
CHUNK = 900  # stay below SQLite's variable limit on older versions


def chunks(items, size=CHUNK):
    items = list(items)
    for i in range(0, len(items), size):
        yield items[i:i + size]


def image_id(study: str) -> str:
    """'s50000028' -> 'I50000028'."""
    return "I" + study[1:]


# --------------------------------------------------------------------------
# 1. Semantic-type filtering
# --------------------------------------------------------------------------

def semantic_types(con, cuis):
    types = defaultdict(set)
    for chunk in chunks(cuis):
        q = f"SELECT DISTINCT CUI, STY FROM MRSTY WHERE CUI IN ({','.join('?' * len(chunk))})"
        for cui, sty in con.execute(q, chunk):
            types[cui].add(sty)
    return types


def filter_concepts(con, image_concepts):
    cuis = {c for pairs in image_concepts.values() for c, _ in pairs}
    types = semantic_types(con, cuis)
    # Concepts unknown to MRSTY are dropped as well.
    kept = {c for c in cuis if types.get(c) and not types[c] & DISALLOWED_SEMANTIC_TYPES}
    print(f"Semantic-type filter: kept {len(kept)} of {len(cuis)} concepts")
    filtered = {img: [(c, r) for c, r in pairs if c in kept]
                for img, pairs in image_concepts.items()}
    return filtered, kept


# --------------------------------------------------------------------------
# 2. Neighbor-aware filtering (NaF)
# --------------------------------------------------------------------------

def naf_scores(image_concepts):
    """Score(image) = sum over its (concept, relation) neighbors of
    rarity(concept) * rarity(relation), where rarity(concept) is one over the
    number of images linked to the concept, and rarity(relation) is one over
    how often the same (concept, relation) pair repeats for this image."""
    images_per_concept = defaultdict(int)
    for pairs in image_concepts.values():
        for concept in {c for c, _ in pairs}:
            images_per_concept[concept] += 1

    scores = {}
    for img, pairs in image_concepts.items():
        repeats = defaultdict(int)
        for pair in pairs:
            repeats[pair] += 1
        scores[img] = sum((1.0 / images_per_concept[c]) * (1.0 / repeats[(c, r)])
                          for c, r in pairs)
    return scores


def naf_select(image_concepts):
    """Add images by descending score until all concepts are covered."""
    all_concepts = {c for pairs in image_concepts.values() for c, _ in pairs}
    scores = naf_scores(image_concepts)
    covered, selected = set(), []
    for img, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        if covered >= all_concepts:
            break
        selected.append(img)
        covered.update(c for c, _ in image_concepts[img])
    print(f"NaF: selected {len(selected)} of {len(image_concepts)} images "
          f"covering {len(covered)} concepts")
    return selected


# --------------------------------------------------------------------------
# 3-5. Edges and cleaning
# --------------------------------------------------------------------------

def concept_relations(con, cuis):
    """MRREL relations (RELA) whose two ends are both in `cuis`."""
    cuis = list(cuis)
    placeholders = ",".join("?" * len(cuis))
    q = (f"SELECT CUI1, RELA, CUI2 FROM MRREL WHERE CUI1 IN ({placeholders}) "
         f"AND CUI2 IN ({placeholders}) AND RELA IS NOT NULL AND RELA != ''")
    try:
        return list(con.execute(q, cuis + cuis))
    except sqlite3.OperationalError as e:
        if "too many SQL variables" not in str(e):
            raise
        # Older SQLite: filter CUI1 in chunks, CUI2 in Python.
        wanted, rows = set(cuis), []
        for chunk in chunks(cuis):
            q = (f"SELECT CUI1, RELA, CUI2 FROM MRREL WHERE CUI1 IN ({','.join('?' * len(chunk))}) "
                 f"AND RELA IS NOT NULL AND RELA != ''")
            rows.extend(r for r in con.execute(q, chunk) if r[2] in wanted)
        return rows


def english_names(con, cuis):
    names = {}
    for chunk in chunks(cuis):
        q = f"SELECT CUI, STR FROM MRCONSO WHERE CUI IN ({','.join('?' * len(chunk))}) AND LAT = 'ENG'"
        for cui, name in con.execute(q, chunk):
            names[cui] = name
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-concepts", required=True, help="JSON written by step 2")
    ap.add_argument("--umls-db", required=True,
                    help="SQLite database with MRCONSO, MRSTY and MRREL (build_umls_db.py)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    with open(args.image_concepts) as f:
        image_concepts = {k: [tuple(p) for p in v] for k, v in json.load(f).items()}
    con = sqlite3.connect(f"file:{os.path.abspath(args.umls_db)}?mode=ro", uri=True)

    filtered, kept = filter_concepts(con, image_concepts)
    selected = naf_select(filtered)

    triplets = list(concept_relations(con, kept))
    n_intra = len(triplets)
    for img in selected:
        for concept, relation in filtered[img]:
            triplets.append((image_id(img), relation.upper(), concept))
    print(f"Edges before cleaning: {n_intra} concept-concept, "
          f"{len(triplets) - n_intra} image-concept")

    names = english_names(con, kept)
    rows, seen = [], set()
    for head, rel, tail in triplets:
        if head == tail or (head, rel, tail) in seen:
            continue
        seen.add((head, rel, tail))
        head_name = f"Image_{head}" if head.startswith("I") else names.get(head)
        tail_name = names.get(tail)
        # Drop concepts without an informative English name.
        if head_name in (None, "Unknown") or tail_name in (None, "Unknown"):
            continue
        rows.append((head, rel, tail, head_name, tail_name))

    os.makedirs(args.out_dir, exist_ok=True)
    kg_path = os.path.join(args.out_dir, "MedMKG.csv")
    with open(kg_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Head", "Relation", "Tail", "Head_Name", "Tail_Name"])
        w.writerows(rows)

    ids_path = os.path.join(args.out_dir, "image_ids.csv")
    with open(ids_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["IID", "Study"])
        for study in image_concepts:
            w.writerow([image_id(study), study])

    images = {r[0] for r in rows if r[0].startswith("I")}
    concepts = {r[2] for r in rows} | {r[0] for r in rows if not r[0].startswith("I")}
    n_ic = sum(1 for r in rows if r[0].startswith("I"))
    print(f"MedMKG: {len(rows)} triplets ({n_ic} image-concept, {len(rows) - n_ic} "
          f"concept-concept), {len(images)} images, {len(concepts)} concepts, "
          f"{len({r[1] for r in rows})} relation types")
    print(f"Saved {kg_path} and {ids_path}")


if __name__ == "__main__":
    main()
