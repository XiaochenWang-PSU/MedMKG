#!/usr/bin/env python3
"""Download only the MIMIC-CXR-JPG images that MedMKG uses.

This repository ships no image data. The images are fetched straight from
PhysioNet with *your own* credentialed PhysioNet account (or your own Google
Cloud project), and are saved so that ``<out>/<Image_Path>`` from
``image_mapping.csv`` points at each file.

Only the Python standard library is needed for the default HTTPS method.
See DATA_DOWNLOAD.md for step-by-step instructions.

Examples
--------
  # Try five files first
  python scripts/download_mimic_subset.py --user YOUR_PHYSIONET_USERNAME --out /data/medmkg --limit 5

  # All 22,671 images in image_mapping.csv (~38 GB)
  python scripts/download_mimic_subset.py --user YOUR_PHYSIONET_USERNAME --out /data/medmkg

  # Only the 4,868 images that appear in MedMKG.csv triplets (~8 GB)
  python scripts/download_mimic_subset.py --user YOUR_PHYSIONET_USERNAME --out /data/medmkg --subset kg

  # Check what is on disk
  python scripts/download_mimic_subset.py --method verify --out /data/medmkg

  # Only write file lists (for wget / your own tools)
  python scripts/download_mimic_subset.py --method list --out /data/medmkg
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import csv
import getpass
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_PREFIX = "physionet.org/files/mimic-cxr-jpg/"
PHYSIONET_BASE = "https://physionet.org/files/mimic-cxr-jpg/{version}/"
GCS_BUCKET = "mimic-cxr-jpg-{version}.physionet.org"
USER_AGENT = "MedMKG-subset-downloader/1.0"
CHUNK = 1 << 20


class AccessError(Exception):
    """Credentials rejected or no access to the dataset: stop everything."""


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------

def load_items(mapping_csv: Path, kg_csv: Path, subset: str):
    """Return a list of (local_rel_path, index_version, path_inside_version)."""
    with open(mapping_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if subset == "kg":
        used = set()
        with open(kg_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for key in ("Head", "Tail"):
                    if r[key].startswith("I"):
                        used.add(r[key])
        rows = [r for r in rows if r["IID"] in used]

    items = []
    for r in rows:
        p = r["Image_Path"].strip()
        if not p.startswith(INDEX_PREFIX):
            sys.exit(f"Unexpected Image_Path in {mapping_csv}: {p}")
        version, inside = p[len(INDEX_PREFIX):].split("/", 1)
        items.append((p, version, inside))
    return items


def is_jpeg(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(3)
            f.seek(-2, os.SEEK_END)
            tail = f.read(2)
    except OSError:
        return False
    return head == b"\xff\xd8\xff" and tail == b"\xff\xd9"


# --------------------------------------------------------------------------
# Download back ends
# --------------------------------------------------------------------------

class _SameHostAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but only resend credentials to the same host and scheme."""

    def __init__(self, host: str, auth_header: str):
        super().__init__()
        self.host = host
        self.auth_header = auth_header

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            parts = urllib.parse.urlsplit(newurl)
            old_scheme = urllib.parse.urlsplit(req.full_url).scheme
            if parts.scheme == old_scheme and parts.hostname == self.host:
                new.add_unredirected_header("Authorization", self.auth_header)
        return new


class HttpsFetcher:
    def __init__(self, base_url: str, user: str, password: str, timeout: float):
        self.base_url = base_url
        token = base64.b64encode(f"{user}:{password}".encode()).decode()
        self.auth_header = f"Basic {token}"
        host = urllib.parse.urlsplit(base_url).hostname
        self.opener = urllib.request.build_opener(
            _SameHostAuthRedirect(host, self.auth_header))
        self.timeout = timeout

    def describe(self, inside: str) -> str:
        return self.base_url + inside

    def fetch(self, inside: str, tmp: Path) -> None:
        url = self.base_url + urllib.parse.quote(inside)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        req.add_unredirected_header("Authorization", self.auth_header)
        try:
            with self.opener.open(req, timeout=self.timeout) as resp:
                expected = resp.headers.get("Content-Length")
                with open(tmp, "wb") as out:
                    shutil.copyfileobj(resp, out, CHUNK)
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise AccessError(
                    "HTTP 401: PhysioNet rejected the username/password.") from None
            if e.code == 403:
                raise AccessError(
                    "HTTP 403: this account has no access to MIMIC-CXR-JPG. Finish "
                    "credentialing and CITI training, then sign the data use "
                    "agreement on the MIMIC-CXR-JPG project page.") from None
            if e.code == 404:
                raise FileNotFoundError(url) from None
            raise
        if expected is not None and tmp.stat().st_size != int(expected):
            raise IOError(f"truncated download ({tmp.stat().st_size} of {expected} bytes)")


class GcsFetcher:
    def __init__(self, bucket: str, project: str):
        try:
            from google.cloud import storage  # type: ignore
            from google.api_core import exceptions as gexc  # type: ignore
        except ImportError:
            sys.exit("The gcs method needs: pip install google-cloud-storage")
        self.gexc = gexc
        client = storage.Client(project=project)
        # Requester pays: egress is billed to `project`.
        self.bucket = client.bucket(bucket, user_project=project)
        self.bucket_name = bucket

    def describe(self, inside: str) -> str:
        return f"gs://{self.bucket_name}/{inside}"

    def fetch(self, inside: str, tmp: Path) -> None:
        try:
            self.bucket.blob(inside).download_to_filename(str(tmp))
        except self.gexc.NotFound:
            raise FileNotFoundError(self.describe(inside)) from None
        except (self.gexc.Forbidden, self.gexc.Unauthorized) as e:
            raise AccessError(
                f"Google Cloud refused access to gs://{self.bucket_name}: {e}. "
                "Link your Google account in PhysioNet (Profile > Cloud), request "
                "cloud access on the project page, and make sure --gcp-project "
                "has billing enabled.") from None


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

class Progress:
    def __init__(self, total: int):
        self.total = total
        self.done = self.skipped = self.failed = self.bytes = 0
        self.lock = threading.Lock()
        self.start = time.time()
        self.last = 0.0

    def update(self, status: str, nbytes: int = 0, force: bool = False):
        with self.lock:
            if status == "ok":
                self.done += 1
                self.bytes += nbytes
            elif status == "skip":
                self.skipped += 1
            else:
                self.failed += 1
            now = time.time()
            if not force and now - self.last < 10:
                return
            self.last = now
            finished = self.done + self.skipped + self.failed
            rate = self.bytes / max(now - self.start, 1e-6)
            left = self.total - finished
            eta = (left * (self.bytes / self.done) / rate) if self.done and rate else 0
            print(f"[{finished}/{self.total}] new {self.done}, already there "
                  f"{self.skipped}, failed {self.failed} | "
                  f"{self.bytes / 1e9:.2f} GB at {rate / 1e6:.1f} MB/s | "
                  f"ETA {eta / 60:.0f} min", flush=True)


def download_one(fetcher, item, out: Path, source_version: str, retries: int):
    local_rel, _index_version, inside = item
    dest = out / local_rel
    if dest.exists() and dest.stat().st_size > 0:
        return "skip", 0, None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    err = None
    for attempt in range(retries + 1):
        try:
            fetcher.fetch(inside, tmp)
            if not is_jpeg(tmp):
                raise IOError("downloaded file is not a complete JPEG "
                              "(an HTML error or login page?)")
            size = tmp.stat().st_size
            os.replace(tmp, dest)
            return "ok", size, None
        except AccessError:
            tmp.unlink(missing_ok=True)
            raise
        except FileNotFoundError as e:
            tmp.unlink(missing_ok=True)
            return "fail", 0, f"not found: {e}"
        except Exception as e:  # network errors, 429/5xx, truncation
            tmp.unlink(missing_ok=True)
            err = f"{type(e).__name__}: {e}"
            if attempt < retries:
                time.sleep(min(60, 2 ** attempt))
    return "fail", 0, err


def run_download(fetcher, items, out: Path, source_version: str, workers: int,
                 retries: int) -> int:
    progress = Progress(len(items))
    failures = []

    # Fetch one file on its own first, so that bad credentials fail fast
    # instead of being hit by several workers at once.
    pending = list(items)
    while pending and len(failures) < 3:
        first = pending.pop(0)
        status, nbytes, err = download_one(fetcher, first, out, source_version, retries)
        progress.update(status, nbytes)
        if status == "fail":
            failures.append((first[0], err))
        if status == "ok":
            break

    stop = threading.Event()
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for item in pending:
            futures[pool.submit(_guarded, stop, fetcher, item, out,
                                source_version, retries)] = item
        try:
            for fut in cf.as_completed(futures):
                status, nbytes, err = fut.result()
                if status == "cancelled":
                    continue
                progress.update(status, nbytes)
                if status == "fail":
                    failures.append((futures[fut][0], err))
        except AccessError:
            stop.set()
            for f in futures:
                f.cancel()
            raise

    _final_report(progress, failures, out)
    return 1 if failures else 0


def _guarded(stop, fetcher, item, out, source_version, retries):
    if stop.is_set():
        return "cancelled", 0, None
    return download_one(fetcher, item, out, source_version, retries)


def _final_report(progress: Progress, failures, out: Path):
    elapsed = time.time() - progress.start
    print(f"\nFinished in {elapsed / 60:.1f} min: {progress.done} downloaded "
          f"({progress.bytes / 1e9:.2f} GB), {progress.skipped} already present, "
          f"{len(failures)} failed.")
    log = out / "medmkg_download_failed.txt"
    if failures:
        with open(log, "w", encoding="utf-8") as f:
            for path, err in failures:
                f.write(f"{path}\t{err}\n")
        print(f"Failed files are listed in {log}. Re-run the same command to retry them.")
    elif log.exists():
        log.unlink()


def run_verify(items, out: Path) -> int:
    missing, broken, total_bytes = [], [], 0
    for local_rel, _, _ in items:
        p = out / local_rel
        if not p.exists():
            missing.append(local_rel)
        elif not is_jpeg(p):
            broken.append(local_rel)
        else:
            total_bytes += p.stat().st_size
    ok = len(items) - len(missing) - len(broken)
    print(f"{ok}/{len(items)} images present and complete "
          f"({total_bytes / 1e9:.2f} GB under {out}).")
    if missing:
        print(f"{len(missing)} missing, e.g. {missing[0]}")
    if broken:
        print(f"{len(broken)} incomplete or not JPEG (delete them and re-run), "
              f"e.g. {broken[0]}")
    return 0 if ok == len(items) else 1


def run_list(items, out: Path, subset: str, source_version: str, base_url: str,
             bucket: str) -> int:
    out.mkdir(parents=True, exist_ok=True)
    names = {
        "files": out / f"medmkg_{subset}_files.txt",
        "urls": out / f"medmkg_{subset}_urls.txt",
        "gcs": out / f"medmkg_{subset}_gcs.txt",
    }
    with open(names["files"], "w", encoding="utf-8", newline="\n") as f_files, \
         open(names["urls"], "w", encoding="utf-8", newline="\n") as f_urls, \
         open(names["gcs"], "w", encoding="utf-8", newline="\n") as f_gcs:
        for _, _, inside in items:
            f_files.write(inside + "\n")
            f_urls.write(base_url + inside + "\n")
            f_gcs.write(f"gs://{bucket}/{inside}\n")
    print(f"Wrote {len(items)} entries to:")
    for p in names.values():
        print(f"  {p}")
    print("\nPlain wget alternative (run inside the --out directory):\n"
          f"  wget -r -N -c -np --user YOUR_PHYSIONET_USERNAME --ask-password "
          f"-i {names['files'].name} --base={base_url}")
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Download only the MIMIC-CXR-JPG images used by MedMKG, "
                    "using your own PhysioNet credentials.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out", required=True, type=Path,
                    help="Download root. Use this as local_root: images land at "
                         "<out>/<Image_Path>.")
    ap.add_argument("--method", choices=["https", "gcs", "verify", "list"],
                    default="https",
                    help="https: PhysioNet download with your account; gcs: Google "
                         "Cloud (requester pays); verify: check files on disk; "
                         "list: only write file lists.")
    ap.add_argument("--subset", choices=["all", "kg"], default="all",
                    help="all: every image in image_mapping.csv; kg: only images "
                         "that appear in MedMKG.csv triplets.")
    ap.add_argument("--user", help="PhysioNet username (https method). The password "
                    "is prompted for, or read from the PHYSIONET_PASSWORD variable.")
    ap.add_argument("--mapping", type=Path, default=REPO_ROOT / "image_mapping.csv")
    ap.add_argument("--kg", type=Path, default=REPO_ROOT / "MedMKG.csv")
    ap.add_argument("--version", default=None,
                    help="MIMIC-CXR-JPG version to download from (default: the "
                         "version in image_mapping.csv, 2.0.0). Files are always "
                         "saved under the index path.")
    ap.add_argument("--workers", type=int, default=4,
                    help="Parallel downloads. Please keep this small; PhysioNet is "
                         "a shared resource.")
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=120, help="Seconds per request.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only handle the first N images (for a quick test).")
    ap.add_argument("--gcp-project", help="Your Google Cloud project ID (gcs method); "
                    "download charges go to this project.")
    ap.add_argument("--gcs-bucket", default=None,
                    help="Bucket name (gcs method). Default: "
                         "mimic-cxr-jpg-<version>.physionet.org; check it against "
                         "the PhysioNet project page.")
    ap.add_argument("--base-url", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    items = load_items(args.mapping, args.kg, args.subset)
    index_versions = sorted({v for _, v, _ in items})
    source_version = args.version or index_versions[0]
    if args.limit:
        items = items[: args.limit]
    base_url = args.base_url or PHYSIONET_BASE.format(version=source_version)
    if not base_url.endswith("/"):
        base_url += "/"
    bucket = args.gcs_bucket or GCS_BUCKET.format(version=source_version)
    out = args.out.expanduser().resolve()

    print(f"{len(items)} images (subset: {args.subset}); index version "
          f"{', '.join(index_versions)}; source version {source_version}; "
          f"local_root = {out}")
    if source_version not in index_versions:
        print(f"Note: downloading from {source_version}, but saving under the "
              f"{index_versions[0]} paths used by image_mapping.csv so the code "
              f"keeps working.")

    if args.method == "verify":
        return run_verify(items, out)
    if args.method == "list":
        return run_list(items, out, args.subset, source_version, base_url, bucket)

    free = shutil.disk_usage(out if out.exists() else out.parent).free
    need = len(items) * 1.7e6  # MedMKG images average ~1.7 MB
    if free < need:
        print(f"Warning: about {need / 1e9:.0f} GB may be needed, "
              f"{free / 1e9:.0f} GB free.")

    out.mkdir(parents=True, exist_ok=True)
    if args.method == "https":
        user = args.user or input("PhysioNet username: ").strip()
        password = os.environ.get("PHYSIONET_PASSWORD") or getpass.getpass(
            f"PhysioNet password for {user}: ")
        fetcher = HttpsFetcher(base_url, user, password, args.timeout)
    else:
        if not args.gcp_project:
            sys.exit("--gcp-project is required for the gcs method.")
        fetcher = GcsFetcher(bucket, args.gcp_project)

    try:
        return run_download(fetcher, items, out, source_version,
                            max(1, args.workers), args.retries)
    except AccessError as e:
        print(f"\nStopped: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the same command to resume; finished files "
              "are kept.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
