#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Scrape Balinese temple (pura) images using Google Custom Search (Programmable Search Engine).
# Reads GOOGLE_API_KEY and GOOGLE_CSE_ID from a .env file
# Optional flags: --resume (skip already-downloaded), --cc (Creative Commons filter)

import argparse
import csv
import hashlib
import os
import re
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image, UnidentifiedImageError
import imagehash
from tqdm import tqdm

# Load .env (GOOGLE_API_KEY, GOOGLE_CSE_ID)
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

API_KEY = os.getenv("GOOGLE_API_KEY", "")
CSE_ID  = os.getenv("GOOGLE_CSE_ID", "")

# Google API
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

DEFAULT_QUERIES = [
    "pura bali",
    "pura hindu bali",
    "candi bentar bali",
    "pelinggih pura",
    "gerbang pura bali",
    "pelataran pura",
    "pura penataran",
    "pura dalem",
    "pura segara",
    "upacara di pura bali",
    "Balinese temple",
    "Balinese Hindu temple",
    "Balinese temple gate",
    "Balinese shrine",
    "Balinese temple courtyard",
    "Pura Besakih",
    "Pura Ulun Danu Beratan",
    "Pura Lempuyang",
    "Pura Tanah Lot",
    "Pura Uluwatu",
]

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/18.3 Safari/605.1.15"
)

def safe_filename(text: str, maxlen: int = 80) -> str:
    text = re.sub(r"[^\w\-\.]+", "_", text)
    return text[:maxlen].strip("_") or "img"

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def google_image_search(service, query, per_query_max=50, throttle=0.3, rights=None):
    """Call Google CSE (image search) up to per_query_max (10 per page)."""
    items = []
    start = 1
    while len(items) < per_query_max and start <= 91:
        try:
            req = dict(q=query, cx=CSE_ID, searchType="image", num=10, start=start, safe="off")
            if rights:
                req["rights"] = rights
            res = service.cse().list(**req).execute()
        except HttpError as e:
            print(f"[WARN] API error on '{query}' start={start}: {e}")
            time.sleep(2.0)
            break
        page_items = res.get("items", [])
        if not page_items:
            break
        items.extend(page_items)
        start += 10
        time.sleep(throttle)
    return items[:per_query_max]

def download_image(url, timeout=15, max_bytes=15_000_000):
    headers = {"User-Agent": UA, "Referer": "https://www.google.com"}
    r = requests.get(url, headers=headers, timeout=timeout, stream=True)
    r.raise_for_status()
    content = BytesIO()
    total = 0
    for chunk in r.iter_content(chunk_size=8192):
        if chunk:
            content.write(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("File terlalu besar.")
    content.seek(0)
    return content

def validate_and_prepare(img_bytes, min_side=256):
    try:
        with Image.open(img_bytes) as im:
            im.verify()
        img_bytes.seek(0)
        with Image.open(img_bytes) as im2:
            w, h = im2.size
            if w < min_side or h < min_side:
                return None, (w, h)
            if im2.mode not in ("RGB", "RGBA"):
                im2 = im2.convert("RGB")
            return im2.copy(), (w, h)
    except (UnidentifiedImageError, OSError):
        return None, None

def main():
    parser = argparse.ArgumentParser(description="Scrape Pura images via Google CSE (.env supported).")
    parser.add_argument("--out", required=True, help="Output folder, e.g., data/raw/pura")
    parser.add_argument("--n", type=int, default=500, help="Target total images")
    parser.add_argument("--min-size", type=int, default=256, help="Minimum side (px)")
    parser.add_argument("--per-query", type=int, default=80, help="Limit per query")
    parser.add_argument("--queries", nargs="*", default=None, help="Custom query list")
    parser.add_argument("--timeout", type=int, default=15, help="HTTP timeout seconds")
    parser.add_argument("--max-per-domain", type=int, default=30, help="Cap per source domain")
    parser.add_argument("--csv", default="metadata.csv", help="CSV filename under output folder")
    parser.add_argument("--resume", action="store_true", help="Resume: skip already-downloaded (uses metadata & filenames)")
    parser.add_argument("--cc", action="store_true", help="Creative Commons only")
    args = parser.parse_args()

    if not API_KEY or not CSE_ID:
        raise SystemExit("Set GOOGLE_API_KEY and GOOGLE_CSE_ID in a .env file first.")

    out_dir = Path(args.out)
    ensure_dir(out_dir)
    csv_path = out_dir / args.csv

    queries = args.queries if args.queries else DEFAULT_QUERIES

    service = build("customsearch", "v1", developerKey=API_KEY)

    rights = None
    if args.cc:
        rights = "cc_publicdomain|cc_attribute|cc_sharealike"

    print("Fetching image URLs from Google CSE...")
    per_query = max(1, min(args.per_query, max(1, args.n // max(1, len(queries)))))
    seen_urls = set()
    candidates = []
    for q in tqdm(queries, desc="Query", unit="q"):
        items = google_image_search(service, q, per_query_max=per_query, rights=rights)
        for it in items:
            link = it.get("link")
            if link and link not in seen_urls:
                seen_urls.add(link)
                candidates.append((q, link))

    print(f"Total candidate URLs: {len(candidates)}")

    phash_set = set()
    sha_set = set()
    domain_count = {}

    # Resume: pre-load metadata & filenames
    if args.resume and csv_path.exists():
        try:
            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("sha256"):
                        sha_set.add(row["sha256"])
                    if row.get("phash"):
                        phash_set.add(row["phash"].lower())
        except Exception:
            pass
        for fp in out_dir.glob("*.jpg"):
            m = re.search(r"_([0-9a-fA-F]{16})\.jpg$", fp.name)
            if m:
                phash_set.add(m.group(1).lower())

    saved = 0
    skipped_small = 0
    skipped_bad = 0
    skipped_dup = 0
    failed = 0

    write_header = True
    mode = "w"
    if args.resume and csv_path.exists():
        mode = "a"
        write_header = False

    with open(csv_path, mode, newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        if write_header:
            writer.writerow(["filename", "url", "query", "domain", "width", "height", "sha256", "phash"])

        for (q, url) in tqdm(candidates, desc="Download", unit="img"):
            if saved >= args.n:
                break
            domain = urlparse(url).netloc or "unknown"
            domain_count.setdefault(domain, 0)
            if domain_count[domain] >= args.max_per_domain:
                continue
            try:
                img_bytes = download_image(url, timeout=args.timeout)
                img_bytes.seek(0)
                sha = hashlib.sha256(img_bytes.read()).hexdigest()
                if sha in sha_set:
                    skipped_dup += 1
                    continue
                img_bytes.seek(0)

                img, wh = validate_and_prepare(img_bytes, min_side=args.min_size)
                if img is None:
                    if wh is None:
                        skipped_bad += 1
                    else:
                        skipped_small += 1
                    continue

                p_hash = str(imagehash.phash(img)).lower()
                if p_hash in phash_set:
                    skipped_dup += 1
                    continue

                base = safe_filename(q, 40)
                fname = f"{base}_{p_hash}.jpg"
                fp = out_dir / fname
                img.save(fp, format="JPEG", quality=92, optimize=True)

                sha_set.add(sha)
                phash_set.add(p_hash)
                domain_count[domain] += 1
                saved += 1

                writer.writerow([fname, url, q, domain, wh[0], wh[1], sha, p_hash])

            except requests.RequestException:
                failed += 1
            except Exception:
                failed += 1

    print("\n=== SUMMARY ===")
    print(f"Saved         : {saved}")
    print(f"Failed        : {failed}")
    print(f"Too small     : {skipped_small}")
    print(f"Bad/not image : {skipped_bad}")
    print(f"Duplicates    : {skipped_dup}")
    print("Output folder :", out_dir.resolve())
    print("Metadata CSV  :", csv_path.resolve())
    top_domains = sorted(domain_count.items(), key=lambda x: x[1], reverse=True)[:10]
    if top_domains:
        print("Top domains   :", top_domains)

if __name__ == "__main__":
    main()
