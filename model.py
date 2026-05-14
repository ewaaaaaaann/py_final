from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


GRID_SIZE = 12
NUM_COLORS = 10
MODEL_VERSION = "simple-features-v1"
RULE_LABELS = ["translate", "recolor", "reflect", "rotate", "grow", "erase", "fill"]
ACTION_DELTAS = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}


SHAPE_TEMPLATES = [
    np.array([[1, 1, 1], [1, 0, 0], [1, 1, 0]], dtype=bool),
    np.array([[1, 0, 1], [1, 1, 0], [0, 1, 0]], dtype=bool),
    np.array([[1, 1, 0, 0], [1, 0, 0, 1], [1, 1, 1, 0], [0, 0, 1, 0]], dtype=bool),
    np.array([[1, 1, 1], [1, 1, 1]], dtype=bool),
]


def _new_grid() -> np.ndarray:
    return np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)


def _random_color(rng: np.random.Generator, exclude: set[int] | None = None) -> int:
    exclude = exclude or set()
    choices = [color for color in range(1, NUM_COLORS) if color not in exclude]
    return int(rng.choice(choices))


def _random_shape(rng: np.random.Generator, *, square: bool = False) -> np.ndarray:
    choices = [shape for shape in SHAPE_TEMPLATES if not square or shape.shape[0] == shape.shape[1]]
    shape = choices[int(rng.integers(0, len(choices)))].copy()
    return np.rot90(shape, k=int(rng.integers(0, 4)))


def _hollow_box(rng: np.random.Generator) -> np.ndarray:
    height = int(rng.integers(4, 7))
    width = int(rng.integers(4, 7))
    shape = np.zeros((height, width), dtype=bool)
    shape[0, :] = True
    shape[-1, :] = True
    shape[:, 0] = True
    shape[:, -1] = True
    return shape


def _stamp(grid: np.ndarray, shape: np.ndarray, top: int, left: int, color: int) -> None:
    window = grid[top : top + shape.shape[0], left : left + shape.shape[1]]
    window[shape] = color


def _place_shape(
    grid: np.ndarray,
    shape: np.ndarray,
    color: int,
    rng: np.random.Generator,
    *,
    margin: int = 0,
    blocked: np.ndarray | None = None,
    row_bounds: tuple[int, int] | None = None,
    col_bounds: tuple[int, int] | None = None,
) -> tuple[int, int]:
    height, width = shape.shape
    min_row, max_row = row_bounds if row_bounds is not None else (margin, GRID_SIZE - height - margin)
    min_col, max_col = col_bounds if col_bounds is not None else (margin, GRID_SIZE - width - margin)

    for _ in range(100):
        top = int(rng.integers(min_row, max_row + 1))
        left = int(rng.integers(min_col, max_col + 1))
        if blocked is not None:
            window = blocked[top : top + height, left : left + width]
            if np.any(window & shape):
                continue
        _stamp(grid, shape, top, left, color)
        return top, left

    raise RuntimeError("could not place shape without overlap")


def _make_example(before: np.ndarray, after: np.ndarray, rule_label: str) -> dict:
    return {"before": before, "after": after, "rule_label": rule_label}


def _generate_translate(rng: np.random.Generator) -> dict:
    before = _new_grid()
    after = _new_grid()
    shape = _random_shape(rng)
    color = _random_color(rng)
    action = str(rng.choice(list(ACTION_DELTAS)))
    dr, dc = ACTION_DELTAS[action]

    row_bounds = (max(0, -dr), GRID_SIZE - shape.shape[0] - max(0, dr))
    col_bounds = (max(0, -dc), GRID_SIZE - shape.shape[1] - max(0, dc))
    top, left = _place_shape(before, shape, color, rng, row_bounds=row_bounds, col_bounds=col_bounds)
    _stamp(after, shape, top + dr, left + dc, color)
    return _make_example(before, after, "translate")


def _generate_recolor(rng: np.random.Generator) -> dict:
    before = _new_grid()
    after = _new_grid()
    shape = _random_shape(rng)
    color_before = _random_color(rng)
    color_after = _random_color(rng, exclude={color_before})
    top, left = _place_shape(before, shape, color_before, rng, margin=1)
    _stamp(after, shape, top, left, color_after)
    return _make_example(before, after, "recolor")


def _generate_reflect(rng: np.random.Generator) -> dict:
    before = _new_grid()
    after = _new_grid()
    shape = _random_shape(rng, square=True)
    reflected = np.fliplr(shape) if rng.random() < 0.5 else np.flipud(shape)
    color = _random_color(rng)
    top, left = _place_shape(before, shape, color, rng, margin=1)
    _stamp(after, reflected, top, left, color)
    return _make_example(before, after, "reflect")


def _generate_rotate(rng: np.random.Generator) -> dict:
    before = _new_grid()
    after = _new_grid()
    shape = _random_shape(rng, square=True)
    rotated = np.rot90(shape, k=1 if rng.random() < 0.5 else -1)
    color = _random_color(rng)
    top, left = _place_shape(before, shape, color, rng, margin=1)
    _stamp(after, rotated, top, left, color)
    return _make_example(before, after, "rotate")


def _generate_grow(rng: np.random.Generator) -> dict:
    before = _new_grid()
    shape = _random_shape(rng)
    color = _random_color(rng)
    _place_shape(before, shape, color, rng, margin=2)

    after = _new_grid()
    padded = np.pad(before == color, 1, mode="constant", constant_values=False)
    grown = np.zeros_like(before, dtype=bool)
    for dr in range(3):
        for dc in range(3):
            grown |= padded[dr : dr + GRID_SIZE, dc : dc + GRID_SIZE]
    after[grown] = color
    return _make_example(before, after, "grow")


def _generate_erase(rng: np.random.Generator) -> dict:
    before = _new_grid()
    primary = _random_shape(rng)
    distractor = _random_shape(rng)
    primary_color = _random_color(rng)
    distractor_color = _random_color(rng, exclude={primary_color})

    _place_shape(before, primary, primary_color, rng, margin=1)
    top, left = _place_shape(before, distractor, distractor_color, rng, margin=1, blocked=before != 0)

    after = before.copy()
    window = after[top : top + distractor.shape[0], left : left + distractor.shape[1]]
    window[distractor] = 0
    return _make_example(before, after, "erase")


def _generate_fill(rng: np.random.Generator) -> dict:
    before = _new_grid()
    shape = _hollow_box(rng)
    color = _random_color(rng)
    top, left = _place_shape(before, shape, color, rng, margin=1)

    after = before.copy()
    after[top + 1 : top + shape.shape[0] - 1, left + 1 : left + shape.shape[1] - 1] = color
    return _make_example(before, after, "fill")


GENERATORS: dict[str, Callable[[np.random.Generator], dict]] = {
    "translate": _generate_translate,
    "recolor": _generate_recolor,
    "reflect": _generate_reflect,
    "rotate": _generate_rotate,
    "grow": _generate_grow,
    "erase": _generate_erase,
    "fill": _generate_fill,
}


def generate_example(seed: int | None = None, rule: str = "random") -> dict:
    rng = np.random.default_rng(seed)
    if rule == "random":
        rule = str(rng.choice(RULE_LABELS))
    if rule not in GENERATORS:
        raise ValueError(f"unknown rule '{rule}'. Expected one of: random, {', '.join(RULE_LABELS)}")
    return GENERATORS[rule](rng)


def changed_cells(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    if before.shape != after.shape:
        raise ValueError("before and after grids must have the same shape")
    return before != after


def make_model_features(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    before = np.asarray(before, dtype=int)
    after = np.asarray(after, dtype=int)
    changed = changed_cells(before, after).astype(np.float32)

    before_hist = np.bincount(before.ravel(), minlength=NUM_COLORS).astype(np.float32) / before.size
    after_hist = np.bincount(after.ravel(), minlength=NUM_COLORS).astype(np.float32) / after.size

    return np.concatenate(
        [
            before.ravel() / (NUM_COLORS - 1),
            after.ravel() / (NUM_COLORS - 1),
            (after - before).ravel() / (NUM_COLORS - 1),
            changed.ravel(),
            before_hist,
            after_hist,
            after_hist - before_hist,
        ]
    ).astype(np.float32)


def train_rule_model(samples_per_rule: int = 500) -> dict:
    features: list[np.ndarray] = []
    labels: list[str] = []

    for rule_index, rule in enumerate(RULE_LABELS):
        for sample_index in range(samples_per_rule):
            example = generate_example(seed=100_000 + rule_index * 10_000 + sample_index, rule=rule)
            features.append(make_model_features(example["before"], example["after"]))
            labels.append(example["rule_label"])

    x = np.vstack(features)
    y = np.asarray(labels)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=7,
        stratify=y,
    )

    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=7,
        n_jobs=-1,
    )
    classifier.fit(x_train, y_train)

    return {
        "classifier": classifier,
        "test_accuracy": float(accuracy_score(y_test, classifier.predict(x_test))),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
    }


def predict_rule(model_bundle: dict, before: np.ndarray, after: np.ndarray) -> list[dict]:
    classifier = model_bundle["classifier"]
    probabilities = classifier.predict_proba([make_model_features(before, after)])[0]
    rows = [
        {"rule": str(rule), "score": float(score)}
        for rule, score in zip(classifier.classes_, probabilities)
    ]
    return sorted(rows, key=lambda row: row["score"], reverse=True)
