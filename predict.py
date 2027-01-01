"""Say which class is in a photo.

    python predict.py photo.jpg
    python predict.py photo.jpg --top-k 2 --min-confidence 0.70 --json
    python predict.py photo.jpg --explain      # saves a Grad-CAM heat-map next to the photo
    python predict.py --source 0               # webcam, press q to quit
    python predict.py --demo                   # train a demo model, predict on a generated image
    python predict.py --list-classes           # print the class names the model knows, then exit
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

import dataset_utils as du
import species_config as sc
from model_checks import check_class_count


def read_sidecar(path: str | Path) -> dict[str, Any]:
    """Return the metadata dict from the .classes.json next to the model. Fails with one clear line
    if it is missing, not valid JSON, or lacks the keys train.py writes."""
    side = Path(path).with_suffix(".classes.json")
    if not side.exists():
        raise SystemExit(f"{side} not found: train.py writes the model and its .classes.json together.")
    try:
        meta = json.loads(side.read_text(encoding="utf-8"))
        size = meta["img_size"]
        if (not isinstance(meta["classes"], list) or not meta["classes"]
                or not (isinstance(size, list) and len(size) == 2 and all(type(v) is int and v > 0 for v in size))):
            raise ValueError("classes must be a non-empty list and img_size must be [height, width] of whole numbers")
    except (ValueError, KeyError, TypeError) as e:  # bad JSON, missing key, or not a JSON object
        raise SystemExit(f"{side} is damaged ({type(e).__name__}: {e}): restore the file train.py wrote with this model.")
    return meta


def load_model(path: str | Path) -> tuple[Any, list[str], tuple[int, int]]:
    for f in (Path(path), Path(path).with_suffix(".classes.json")):  # check before the slow TensorFlow import
        if not f.exists():
            raise SystemExit(f"{f} not found: train.py writes the model and its .classes.json together.")
    meta = read_sidecar(path)
    import tensorflow as tf
    model = tf.keras.models.load_model(path)
    check_class_count(model, meta["classes"])
    return model, meta["classes"], tuple(meta["img_size"])


def list_classes(path: str | Path) -> None:
    """Print the class names saved next to the model, one per line. No TensorFlow needed."""
    for name in read_sidecar(path)["classes"]:
        print(name)


def describe(probs: NDArray[Any], classes: Sequence[str], top_k: int, min_conf: float) -> dict[str, Any]:
    order = np.argsort(probs)[::-1]
    best = int(order[0])
    unknown = probs[best] < min_conf
    label = (f"unknown (best guess {classes[best]} - {probs[best]:.0%}, below threshold)" if unknown
             else f"{classes[best]} ({probs[best]:.0%})")
    top = [{"class": classes[i], "probability": round(float(probs[i]), 4)} for i in order[:top_k]]
    return {"prediction": "unknown" if unknown else classes[best], "label": label, "top": top}


def grad_cam(model: Any, arr: NDArray[Any]) -> NDArray[Any]:
    """Heat-map (0-1) of where the last conv layer looked for the predicted class."""
    if not any(layer.name == "last_conv" for layer in model.layers):  # check before the TensorFlow import
        raise SystemExit("this model has no layer named 'last_conv', so --explain cannot draw a heat-map: "
                         "retrain with train.py, which names that layer.")
    import tensorflow as tf
    with tf.GradientTape() as tape:
        x = tf.convert_to_tensor(arr[None])
        for layer in model.layers:  # manual forward pass: a loaded Sequential has no functional graph
            x = layer(x, training=False)
            if layer.name == "last_conv":
                maps = x
        score = tf.reduce_max(x[0])
    grads = tape.gradient(score, maps)
    cam = tf.nn.relu(tf.reduce_sum(maps[0] * tf.reduce_mean(grads, axis=(0, 1, 2)), axis=-1)).numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def save_overlay(arr: NDArray[Any], cam: NDArray[Any], out: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    heat = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(arr.shape[1::-1], Image.BILINEAR)) / 255
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(arr), ax.imshow(heat, cmap="jet", alpha=0.4), ax.axis("off")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def webcam(model: Any, classes: Sequence[str], size: tuple[int, int], min_conf: float, index: int) -> None:
    import cv2  # opencv-python, only needed for this mode
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {index}")
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(cv2.resize(frame, (size[1], size[0])), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        text = describe(model.predict(rgb[None], verbose=0)[0], classes, 1, min_conf)["label"]
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("predict (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number of at least 1, got {text}")
    return value


def camera_index(text: str) -> int:
    if not text.isdecimal():  # isdigit() also accepts "²", which int() rejects
        raise argparse.ArgumentTypeError(f"must be a camera number like 0, got {text}")
    return int(text)


def probability(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 <= value <= 1:  # also rejects nan
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text}")
    return value


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", nargs="?")
    ap.add_argument("--model", default="primate_model.keras")
    ap.add_argument("--top-k", type=positive_int, default=3)
    ap.add_argument("--min-confidence", type=probability, default=0.0,
                    help="below this the answer is 'unknown' (try 0.70 for photos that may not be one of the trained classes)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--explain", action="store_true", help="save a Grad-CAM heat-map")
    ap.add_argument("--source", type=camera_index, help="webcam index, e.g. 0")
    ap.add_argument("--demo", action="store_true", help="train a 1-epoch demo model, predict on a generated image")
    ap.add_argument("--species-config", metavar="FILE",
                    help="species.json: check that the model was trained on exactly these classes")
    ap.add_argument("--list-classes", action="store_true",
                    help="print the class names saved with the model, then exit")
    args = ap.parse_args()
    if args.top_k < 1:
        ap.error("--top-k must be at least 1")
    if not 0.0 <= args.min_confidence <= 1.0:
        ap.error("--min-confidence must be between 0 and 1")
    if args.json and (args.list_classes or args.source is not None):
        ap.error("--json works only with a photo or --demo")
    if args.demo and args.species_config:
        # The species check reads the model's .classes.json, but --demo trains its own model, so the check would test the wrong model.
        ap.error("--demo cannot be combined with --species-config: the check would test the default model, not the demo model")

    if args.species_config:
        try:
            expected = sc.class_names(args.species_config)
        except ValueError as e:
            ap.error(str(e))
        known = sorted(read_sidecar(args.model)["classes"])
        if known != expected:
            raise SystemExit(f"{args.model} knows {known} but {args.species_config} lists {expected}")
    if args.list_classes:
        if args.photo or args.source is not None or args.demo:
            ap.error("--list-classes takes no photo, --source or --demo")
        return list_classes(args.model)
    if args.source is not None and args.photo:
        ap.error("give a photo or --source, not both")
    if args.explain and args.source is not None:
        ap.error("--explain needs a photo; it does nothing with --source")
    if not args.photo and args.source is None and not args.demo:
        ap.error("give a photo, --source, or --demo")
    if args.demo and (args.photo or args.source is not None):
        ap.error("--demo makes its own photo: give no photo and no --source")  # before any training starts
    if args.demo:
        tmp = Path(tempfile.mkdtemp(prefix="primates_demo_"))
        args.model = str(tmp / "demo_model.keras")
        # With --json, stdout must hold only the JSON object, so training output goes to stderr.
        subprocess.check_call([sys.executable, str(Path(__file__).parent / "train.py"),
                               "--demo", "--model-out", args.model],
                              stdout=sys.stderr if args.json else None)
        args.photo = str(tmp / "stand_in.jpg")
        du.synthetic_image(du.DEMO_CLASSES["gorilla"], 256, np.random.default_rng(1)).save(args.photo)
        print("\nDEMO: predicting on a generated image that is NOT a primate.",
              file=sys.stderr if args.json else sys.stdout)
    model, classes, size = load_model(args.model)
    if args.source is not None:
        return webcam(model, classes, size, args.min_confidence, args.source)
    try:
        arr = du.load_array(args.photo, size)
    except OSError as e:  # missing file, or not an image (PIL's UnidentifiedImageError is an OSError)
        raise SystemExit(f"cannot read {args.photo}: {e}")
    result = describe(model.predict(arr[None], verbose=0)[0], classes, args.top_k, args.min_confidence)
    if args.json:
        print(json.dumps({k: result[k] for k in ("prediction", "top")}))
    else:
        print(result["label"])
        for t in result["top"]:
            print(f"  {t['class']}: {t['probability']:.1%}")
    if args.explain:
        out = Path(args.photo).with_suffix(".gradcam.png")
        save_overlay(arr, grad_cam(model, arr), out)
        print(f"Grad-CAM saved to {out}", file=sys.stderr)  # stderr keeps --json output parseable


if __name__ == "__main__":
    main()
