"""Species config: which classes to use, optionally with iNaturalist taxa (stdlib json only).

species.json looks like:
    {"species": [{"name": "lion", "taxon_name": "Panthera leo", "taxon_id": 41964},
                 {"name": "zebra"}]}
Each entry needs "name" (also the data/<name> folder). "taxon_id" (whole number) and
"taxon_name" are optional and only used by scripts/build_dataset.py; with neither, the
name itself is searched on iNaturalist. A plain string entry is shorthand for {"name": ...}.
"""
import json
from pathlib import Path
from typing import Any

# The original behaviour: used whenever no --species-config is given.
DEFAULT_TAXA = {"chimpanzee": "Pan troglodytes", "gorilla": "Gorilla", "orangutan": "Pongo"}


def default_species() -> list[dict[str, Any]]:
    return [{"name": n, "taxon_name": t, "taxon_id": None} for n, t in DEFAULT_TAXA.items()]


def load_species_config(path: str | Path) -> list[dict[str, Any]]:
    """Return [{"name", "taxon_name", "taxon_id"}, ...]. Raises ValueError with one clear line."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise ValueError(f"cannot read species config {path}: {e}")
    except ValueError as e:
        raise ValueError(f"species config {path} is not valid JSON: {e}")
    items = raw.get("species") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f'species config {path} must hold a non-empty "species" list')
    out, seen = [], set()
    for i, item in enumerate(items):
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            raise ValueError(f"species config {path}: entry {i} must be a string or an object")
        name = item.get("name")
        if (not isinstance(name, str) or not name.strip() or name != name.strip()
                or any(c in name for c in '/\\:*?"<>|') or name.startswith(".") or name in (".", "..")):
            raise ValueError(f"species config {path}: entry {i} needs a plain folder-safe \"name\", got {name!r}")
        # Windows and macOS folders are case-insensitive, so "Lion" and "lion" would share data/lion.
        key = name.casefold()
        if key in seen:
            raise ValueError(f"species config {path}: duplicate name {name!r} (names differing only in case share one folder)")
        seen.add(key)
        tid = item.get("taxon_id")
        if tid is not None and (type(tid) is not int or tid < 1):
            raise ValueError(f"species config {path}: {name!r} taxon_id must be a positive whole number")
        tname = item.get("taxon_name")
        if tname is not None and (not isinstance(tname, str) or not tname.strip()):
            raise ValueError(f"species config {path}: {name!r} taxon_name must be a non-empty string")
        out.append({"name": name, "taxon_name": tname, "taxon_id": tid})
    return out


def class_names(path: str | Path) -> list[str]:
    """Sorted class names from a config (sorted = label order used by train.py)."""
    return sorted(s["name"] for s in load_species_config(path))
