"""Download openly licensed animal photos from iNaturalist into data/<class>/.

    python scripts/build_dataset.py --per-class 100                      # chimpanzee, gorilla, orangutan
    python scripts/build_dataset.py --species-config species.json        # any species list

Only research-grade observations with a Creative Commons licence are used, and
only the FIRST photo of each observation, so no two photos share an observation
(this keeps the train/validation/test split free of same-animal leakage).
Credits go to data/LICENSES.csv. Photos are not committed (see .gitignore).
"""
import argparse
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import species_config as sc  # noqa: E402

API = "https://api.inaturalist.org/v1/observations"
TAXA = sc.DEFAULT_TAXA
LICENSES = "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa"  # no -nd: we resize photos
ALLOWED = set(LICENSES.split(","))


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "animal-classifier-dataset-builder"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--species-config", metavar="FILE", help="species.json listing the classes to download")
    args = ap.parse_args()

    if args.species_config:
        try:
            species = sc.load_species_config(args.species_config)
        except ValueError as e:
            ap.error(str(e))
    else:
        species = sc.default_species()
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
        for sp in species:
            cls = sp["name"]
            (out / cls).mkdir(parents=True, exist_ok=True)
            got, page = 0, 1
            while got < args.per_class:
                taxon = ({"taxon_id": sp["taxon_id"]} if sp["taxon_id"]
                         else {"taxon_name": sp["taxon_name"] or cls})
                q = urllib.parse.urlencode({
                    **taxon, "quality_grade": "research", "photo_license": LICENSES,
                    "photos": "true", "per_page": 50, "page": page, "order_by": "id"})
                try:
                    results = json.loads(get(f"{API}?{q}"))["results"]
                    if not isinstance(results, list):
                        raise TypeError(f"'results' is {type(results).__name__}, not a list")
                except (OSError, ValueError, KeyError, TypeError) as e:
                    # keep the credits already written (the finally below); stop with one clear line
                    raise SystemExit(f"iNaturalist request failed for {cls} (page {page}): {e}. "
                                     "Rerun the same command later; photos already on disk are kept.")
                if not results:
                    break
                for obs in results:
                    if not isinstance(obs, dict) or not isinstance(obs.get("id"), int):
                        continue  # malformed entry (id must be an int: it becomes the file name): skip it
                    # the API filter matches if ANY photo qualifies, so check the first photo's own licence
                    photos = obs.get("photos")
                    photo = photos[0] if isinstance(photos, list) and photos and isinstance(photos[0], dict) else {}
                    lic = photo.get("license_code")
                    # a list or dict licence is unhashable: "in ALLOWED" would raise TypeError, so check the type first
                    if not isinstance(lic, str) or lic not in ALLOWED or got >= args.per_class:
                        continue
                    name = f"{obs['id']}.jpg"
                    if (cls, name) in rows and (out / cls / name).is_file():
                        got += 1
                        continue
                    url = photo.get("url")
                    if not isinstance(url, str) or not url:  # a non-string URL would raise AttributeError below
                        continue
                    try:
                        data = get(url.replace("square", "medium"))
                    except OSError as e:  # one bad download must not lose the credits for the rest
                        print(f"skip {name}: {e}")
                        continue
                    (out / cls / name).write_bytes(data)
                    user = obs.get("user")
                    login = user.get("login", "") if isinstance(user, dict) else ""
                    rows[(cls, name)] = [cls, name, obs["id"], lic, login, obs.get("uri", "")]
                    got += 1
                    time.sleep(0.2)  # be polite to the API
                page += 1
            print(f"{cls}: {got} photos")
    finally:
        with open(out / "LICENSES.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["class", "file", "observation_id", "license", "observer", "url"])
            # only credit photos that are still on disk (a deleted photo must not stay credited)
            w.writerows(row for (cls, name), row in rows.items() if (out / cls / name).is_file())


if __name__ == "__main__":
    main()
