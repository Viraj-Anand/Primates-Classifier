"""Download openly licensed primate photos from iNaturalist into data/<class>/.

    python scripts/build_dataset.py --per-class 100

Only research-grade observations with a Creative Commons licence are used, and
only the FIRST photo of each observation, so no two photos share an observation
(this keeps the train/validation/test split free of same-animal leakage).
Credits go to data/LICENSES.csv. Photos are not committed (see .gitignore).
"""
import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.inaturalist.org/v1/observations"
TAXA = {"chimpanzee": "Pan troglodytes", "gorilla": "Gorilla", "orangutan": "Pongo"}
LICENSES = "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa"  # no -nd: we resize photos
ALLOWED = set(LICENSES.split(","))


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "primates-classifier-dataset-builder"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--per-class", type=int, default=100)
    args = ap.parse_args()

    if args.per_class < 1:
        ap.error("--per-class must be at least 1")

    out = Path(args.out)
    lic_path = out / "LICENSES.csv"
    rows = {}  # (class, file) -> credit row; reruns keep photos already on disk with a credit
    if lic_path.is_file():
        with open(lic_path, newline="", encoding="utf-8") as f:
            for row in list(csv.reader(f))[1:]:
                if len(row) >= 2:
                    rows.setdefault((row[0], row[1]), row)
    try:
        for cls, taxon in TAXA.items():
            (out / cls).mkdir(parents=True, exist_ok=True)
            got, page = 0, 1
            while got < args.per_class:
                q = urllib.parse.urlencode({
                    "taxon_name": taxon, "quality_grade": "research", "photo_license": LICENSES,
                    "photos": "true", "per_page": 50, "page": page, "order_by": "id"})
                results = json.loads(get(f"{API}?{q}"))["results"]
                if not results:
                    break
                for obs in results:
                    # the API filter matches if ANY photo qualifies, so check the first photo's own licence
                    photo = (obs.get("photos") or [{}])[0]
                    lic = photo.get("license_code")
                    if lic not in ALLOWED or got >= args.per_class:
                        continue
                    name = f"{obs['id']}.jpg"
                    if (cls, name) in rows and (out / cls / name).is_file():
                        got += 1
                        continue
                    url = photo.get("url")
                    if not url:
                        continue
                    try:
                        data = get(url.replace("square", "medium"))
                    except OSError as e:  # one bad download must not lose the credits for the rest
                        print(f"skip {name}: {e}")
                        continue
                    (out / cls / name).write_bytes(data)
                    rows[(cls, name)] = [cls, name, obs["id"], lic, (obs.get("user") or {}).get("login", ""), obs.get("uri", "")]
                    got += 1
                    time.sleep(0.2)  # be polite to the API
                page += 1
            print(f"{cls}: {got} photos")
    finally:
        with open(out / "LICENSES.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["class", "file", "observation_id", "license", "observer", "url"])
            w.writerows(rows.values())


if __name__ == "__main__":
    main()
