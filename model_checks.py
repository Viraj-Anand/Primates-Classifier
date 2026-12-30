"""Checks on a loaded model that need no numpy, Pillow or TensorFlow, so their tests always run."""


from typing import Any, Sequence


def check_class_count(model: Any, classes: Sequence[str]) -> None:
    """One clear line if the sidecar's class list does not match the model's output size."""
    shape = getattr(model, "output_shape", None)
    n = shape[-1] if isinstance(shape, tuple) and shape else None  # a list means several outputs: skip
    if isinstance(n, int) and n != len(classes):
        raise SystemExit(f"model has {n} outputs but the .classes.json lists {len(classes)} classes: "
                         "the file is damaged or does not match this model.")
