"""Everything about the photo folder that does not need TensorFlow:
class discovery, validation, duplicate detection, image loading, demo data."""
import hashlib
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

IMG_SIZE = (256, 256)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_PER_CLASS = 3        # below this a train/val/test split is impossible
WARN_PER_CLASS = 30      # below this the test accuracy is mostly noise
NEAR_DUP_BITS = 5        # perceptual-hash distance that counts as "the same photo"
IGNORED_FILES = {"thumbs.db", "desktop.ini"}  # OS litter, not worth a warning
DEMO_CLASSES = {"chimpanzee": (70, 50, 40), "gorilla": (60, 60, 65), "orangutan": (200, 110, 40)}


def discover_classes(data_dir: str | Path, only: Sequence[str] | None = None) -> list[str]:
    """Every sub-folder of data_dir is a class; the folder name is the class name.
    only: optional list of class names (e.g. from a species config); then exactly those
    folders are used, and a missing one is an error."""
    root = Path(data_dir)
    if not root.is_dir():
        raise SystemExit(f"Data folder not found: {root}")
    if only is not None:
        missing = [n for n in only if not (root / n).is_dir()]
        if missing:
            raise SystemExit(f"Species config lists classes with no folder in {root}: {', '.join(missing)}")
        return sorted(only)
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def count_images_per_class(data_dir: str | Path) -> dict[str, int]:
    """Return {class_name: number of files directly inside that class folder with an image extension}.
    Extension only, no decoding: cheap, so it is for quick summaries, not for validation (use scan)."""
    root = Path(data_dir)
    return {
        name: sum(
            1
            for p in (root / name).iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in EXTENSIONS
        )
        for name in discover_classes(root)
    }


def is_image(path: str | Path) -> bool:
    """True if the file really decodes as an image (checked by content, not by name).
    Decodes the whole image: verify() alone accepts a truncated JPEG, which then fails in load_array."""
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False


def scan(data_dir: str | Path, only: Sequence[str] | None = None
         ) -> tuple[list[str], list[tuple[str, int]], list[tuple[str, str]]]:
    """Return (classes, photos, skipped). photos is [(path, label)], skipped is [(path, reason)]."""
    classes = discover_classes(data_dir, only)
    photos, skipped = [], []
    for label, name in enumerate(classes):
        for p in sorted((Path(data_dir) / name).iterdir()):
            if p.is_dir():
                skipped.append((str(p), "sub-folder ignored: photos must sit directly inside the class folder"))
                continue
            if not p.is_file() or p.name.startswith(".") or p.name.lower() in IGNORED_FILES:
                continue
            ext = p.suffix.lower()
            if ext in (".heic", ".heif"):
                skipped.append((str(p), "HEIC is not supported: convert to JPEG (or pip install pillow-heif)"))
            elif ext not in EXTENSIONS:
                skipped.append((str(p), f"unsupported file type {ext or '(none)'}"))
            elif not is_image(p):
                skipped.append((str(p), "unreadable or corrupt image"))
            else:
                photos.append((str(p), label))
    return classes, photos, skipped


def file_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def average_hash(path: str | Path, size: int = 8) -> NDArray[np.bool_]:
    """64-bit perceptual hash: shrink to 8x8 grey, one bit per pixel above the mean."""
    with Image.open(path) as im:
        px = np.asarray(ImageOps.exif_transpose(im).convert("L").resize((size, size), Image.LANCZOS), dtype=float)
    return (px > px.mean()).flatten()


def duplicate_clusters(paths: Sequence[str], max_bits: int = NEAR_DUP_BITS) -> list[list[str]]:
    """Group photos that are byte-identical or look the same (hash distance <= max_bits).
    Returns clusters with more than one photo. O(n^2) comparisons, one numpy row op per photo."""
    hashes = np.array([average_hash(p) for p in paths])
    parent = list(range(len(paths)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(paths)):
        near = np.count_nonzero(hashes[i] != hashes[i + 1:], axis=1) <= max_bits
        for j in np.flatnonzero(near) + i + 1:
            parent[find(i)] = find(j)
    groups = {}
    for i, p in enumerate(paths):
        groups.setdefault(find(i), []).append(p)
    return [g for g in groups.values() if len(g) > 1]


def print_groups(groups: Sequence[Sequence[str]], limit: int = 10) -> None:
    for g in groups[:limit]:
        print("  " + "  ==  ".join(Path(p).name for p in g))
    if len(groups) > limit:
        print(f"  ... and {len(groups) - limit} more")


def check_data(data_dir: str | Path, only: Sequence[str] | None = None) -> bool:
    """Print a preflight report. Returns True if training is possible."""
    classes, photos, skipped = scan(data_dir, only)
    print(f"Data folder: {data_dir}")
    if len(classes) < 2:
        print(f"  ERROR: need at least 2 class folders, found {len(classes)}: {classes}")
        return False
    ok = True
    counts = {c: sum(1 for _, l in photos if l == i) for i, c in enumerate(classes)}
    print(f"Classes ({len(classes)}, alphabetical = label order):")
    for c, n in counts.items():
        note = ""
        if n < MIN_PER_CLASS:
            note, ok = f"  ERROR: need at least {MIN_PER_CLASS}", False
        elif n < WARN_PER_CLASS:
            note = f"  warning: under {WARN_PER_CLASS} photos, test accuracy will be noisy"
        print(f"  {c:<14}{n:>5} usable photos{note}")
    print(f"Total usable photos: {len(photos)}")
    if skipped:
        print(f"Skipped files ({len(skipped)}):")
        for path, why in skipped[:10]:
            print(f"  {path}: {why}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")
    exact = {}
    for p, _ in photos:
        exact.setdefault(file_hash(p), []).append(p)
    exact = [g for g in exact.values() if len(g) > 1]
    near = duplicate_clusters([p for p, _ in photos])
    print(f"Exact duplicate groups: {len(exact)}")
    print_groups(exact)
    print(f"Near-duplicate groups (hash distance <= {NEAR_DUP_BITS}): {len(near)}")
    print_groups(near)
    if near:
        print("  train.py keeps each group inside one split, so burst photos cannot leak between sets.")
    _, _, test = split(photos, 42, near)  # same seed as train.py's default, so this matches a real run
    for i, c in enumerate(classes):
        if counts[c] >= MIN_PER_CLASS and not any(l == i for _, l in test):
            print(f"  ERROR: {c} has no test photos (its photos are near-duplicates, so they all stay in train)")
            ok = False
    print("Result: " + ("OK to train." if ok else "NOT ready, fix the errors above."))
    return ok


def split(photos: Sequence[tuple[str, int]], seed: int, groups: Sequence[Sequence[str]] = ()
          ) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[tuple[str, int]]]:
    """About 70% train / 20% validation / 10% test, made once inside each class.
    Photos in the same duplicate group always land in the same set. A group only goes to
    test or validation if it fits that quota, so one large burst cannot fill a set, and
    every class keeps at least one group in train."""
    rng = random.Random(seed)
    cluster = {p: i for i, g in enumerate(groups) for p in g}
    sets = {"train": [], "val": [], "test": []}
    where = {}  # group id -> set name; a group that spans two classes must follow its first placement
    for label in sorted({l for _, l in photos}):
        units = {}
        for p, l in photos:
            if l == label:
                units.setdefault(cluster.get(p, p), []).append((p, l))
        total = sum(len(u) for u in units.values())
        free = []
        for key, u in units.items():
            if key in where:
                sets[where[key]] += u
            else:
                free.append((key, u))
        rng.shuffle(free)
        n_test, n_val = max(1, int(total * 0.1)), max(1, int(total * 0.2))
        a, b, rest = [], [], []  # a: test units, b: validation units, rest: train units
        a_size = b_size = 0
        for key, u in free:
            if a_size + len(u) <= n_test:
                a.append((key, u))
                a_size += len(u)
            elif b_size + len(u) <= n_val:
                b.append((key, u))
                b_size += len(u)
            else:
                rest.append((key, u))
        forced_train = any(where.get(k) == "train" for k in units)
        if not rest and not forced_train and (a or b):  # tiny class: keep one group for training
            rest.append((b or a).pop())
        for name, group in (("test", a), ("val", b), ("train", rest)):
            for key, u in group:
                where[key] = name
                sets[name] += u
    # A class must keep at least one training photo. If a duplicate group shared with another
    # class took its last photos into test or validation, move that whole group into train.
    for label in sorted({l for _, l in photos}):
        if any(l == label for _, l in sets["train"]):
            continue
        for name in ("test", "val"):
            hit = next(((p, l) for p, l in sets[name] if l == label), None)
            if hit is None:
                continue
            key = cluster.get(hit[0], hit[0])
            moved = [(p, l) for p, l in sets[name] if cluster.get(p, p) == key]
            sets[name] = [(p, l) for p, l in sets[name] if cluster.get(p, p) != key]
            sets["train"] += moved
            where[key] = "train"
            break
    return sets["train"], sets["val"], sets["test"]


def load_array(path: str | Path, size: tuple[int, int] = IMG_SIZE, scale: bool = True) -> NDArray[Any]:
    """Photo -> array (H, W, 3): float32 0-1 if scale, else uint8. Handles EXIF rotation and webp."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB").resize((size[1], size[0]), Image.BILINEAR)
    a = np.asarray(im, dtype=np.uint8)
    return a.astype(np.float32) / 255.0 if scale else a


def synthetic_image(base_rgb: Sequence[int], size: int = 256,
                    rng: np.random.Generator | None = None) -> Image.Image:
    """Plain coloured noise. Not a primate: it only exercises the code."""
    rng = rng or np.random.default_rng()
    noise = rng.normal(0, 35, (size, size, 3))
    return Image.fromarray(np.clip(np.array(base_rgb) + noise, 0, 255).astype(np.uint8))


def make_demo_dataset(root: str | Path, per_class: int = 100, size: int = 256, seed: int = 0) -> Path:
    """Write per_class synthetic JPEGs for each demo class into root/<class>/."""
    rng = np.random.default_rng(seed)
    for name, rgb in DEMO_CLASSES.items():
        folder = Path(root) / name
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            synthetic_image(rgb, size, rng).save(folder / f"{name}_{i:03d}.jpg", quality=90)
    return Path(root)
