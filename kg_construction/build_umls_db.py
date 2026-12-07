#!/usr/bin/env python3
"""Load the UMLS tables used by step 3 into one SQLite database.

Reads MRCONSO.RRF (concept names), MRSTY.RRF (semantic types) and MRREL.RRF
(relations) from a UMLS Metathesaurus release and writes them, with indexes,
to a SQLite file. MedMKG was built with UMLS 2020AA. You need a UMLS license:
https://www.nlm.nih.gov/research/umls/

Example:
  python build_umls_db.py --meta-dir /path/to/2020AA/META --out work/umls.db

MRREL is large (several GB), so expect this to take a while and need roughly
as much free disk space as the three RRF files together.
"""

import argparse
import os
import sqlite3
import time

# Column layouts from the UMLS reference manual. Only these columns are stored.
TABLES = {
    "MRCONSO": ["CUI", "LAT", "TS", "LUI", "STT", "SUI", "ISPREF", "AUI", "SAUI", "SCUI",
                "SDUI", "SAB", "TTY", "CODE", "STR", "SRL", "SUPPRESS", "CVF"],
    "MRSTY": ["CUI", "TUI", "STN", "STY", "ATUI", "CVF"],
    "MRREL": ["CUI1", "AUI1", "STYPE1", "REL", "CUI2", "AUI2", "STYPE2", "RELA", "RUI",
              "SRUI", "SAB", "SL", "RG", "DIR", "SUPPRESS", "CVF"],
}
KEEP = {
    "MRCONSO": ["CUI", "LAT", "TS", "STT", "ISPREF", "SAB", "TTY", "STR"],
    "MRSTY": ["CUI", "TUI", "STY"],
    "MRREL": ["CUI1", "REL", "RELA", "CUI2", "SAB"],
}
INDEXES = {
    "MRCONSO": ["CUI"],
    "MRSTY": ["CUI"],
    "MRREL": ["CUI1", "CUI2"],
}


def load_table(con, name, path, batch=200_000):
    columns = TABLES[name]
    keep = KEEP[name]
    pos = [columns.index(c) for c in keep]
    con.execute(f"DROP TABLE IF EXISTS {name}")
    con.execute(f"CREATE TABLE {name} ({', '.join(c + ' TEXT' for c in keep)})")
    sql = f"INSERT INTO {name} VALUES ({','.join('?' * len(keep))})"
    rows, n, start = [], 0, time.time()
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            fields = line.rstrip("\n").split("|")
            if len(fields) < len(columns):
                continue
            rows.append([fields[i] for i in pos])
            if len(rows) >= batch:
                con.executemany(sql, rows)
                n += len(rows)
                rows = []
                print(f"  {name}: {n:,} rows ({time.time() - start:.0f}s)", end="\r", flush=True)
    if rows:
        con.executemany(sql, rows)
        n += len(rows)
    for col in INDEXES[name]:
        con.execute(f"CREATE INDEX idx_{name.lower()}_{col.lower()} ON {name} ({col})")
    con.commit()
    print(f"  {name}: {n:,} rows loaded in {time.time() - start:.0f}s        ")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta-dir", required=True,
                    help="Folder with MRCONSO.RRF, MRSTY.RRF and MRREL.RRF")
    ap.add_argument("--out", required=True, help="SQLite file to create")
    ap.add_argument("--tables", nargs="+", default=list(TABLES), choices=list(TABLES))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    con = sqlite3.connect(args.out)
    con.execute("PRAGMA journal_mode = OFF")
    con.execute("PRAGMA synchronous = OFF")
    for name in args.tables:
        path = os.path.join(args.meta_dir, f"{name}.RRF")
        if not os.path.exists(path):
            raise SystemExit(f"Missing {path}")
        print(f"Loading {path}")
        load_table(con, name, path)
    con.close()
    print(f"Done: {args.out}")


if __name__ == "__main__":
    main()
