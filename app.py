from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.colors import BoundaryNorm, ListedColormap

from model import MODEL_VERSION, changed_cells, generate_example, predict_rule, train_rule_model

GRID_COLORS = [
    "#0b1020",
    "#2563eb",
    "#dc2626",
    "#16a34a",
    "#facc15",
    "#94a3b8",
    "#c026d3",
    "#f97316",
    "#06b6d4",
    "#7f1d1d",
]


def plot_grid(grid: np.ndarray, title: str = ""):
    arr = np.asarray(grid, dtype=int)
    cmap = ListedColormap(GRID_COLORS)
    norm = BoundaryNorm(np.arange(-0.5, 10.5, 1), cmap.N)

    fig, ax = plt.subplots(figsize=(4.1, 4.1))
    ax.imshow(arr, cmap=cmap, norm=norm, interpolation="nearest")
    _style_grid_axes(ax, arr.shape)
    if title:
        ax.set_title(title, fontsize=11, pad=8)

    fig.tight_layout(pad=0.5)
    return fig


def plot_changed_mask(mask: np.ndarray, title: str = "Changed cells"):
    arr = np.asarray(mask, dtype=int)
    cmap = ListedColormap(["#f8fafc", "#ef4444"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)

    fig, ax = plt.subplots(figsize=(4.1, 4.1))
    ax.imshow(arr, cmap=cmap, norm=norm, interpolation="nearest")
    _style_grid_axes(ax, arr.shape)
    ax.set_title(title, fontsize=11, pad=8)
    fig.tight_layout(pad=0.5)
    return fig


def _style_grid_axes(ax, shape: tuple[int, int]) -> None:
    rows, cols = shape
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="#e2e8f0", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
        spine.set_linewidth(1.0)


st.set_page_config(page_title="Matrix Transformation Classifier", layout="wide")

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1120px;
        padding-top: 1.9rem;
        padding-bottom: 2rem;
    }
    h1, h2, h3 {
        letter-spacing: 0;
    }
    h1 {
        font-size: 2.55rem;
    }
    button {
        border-radius: 6px !important;
    }
    div.stButton > button[kind="primary"] {
        background: #2563eb;
        border-color: #2563eb;
        color: #ffffff;
    }
    div.stButton {
        padding-top: 0;
        margin-bottom: 1rem;
    }
    .prediction-line {
        margin-top: 0.7rem;
        padding: 0.75rem 0;
        border-top: 1px solid rgba(148, 163, 184, 0.28);
        border-bottom: 1px solid rgba(148, 163, 184, 0.28);
        font-size: 1.05rem;
    }
    .prediction-rule {
        color: #60a5fa;
        font-weight: 700;
        font-size: 1.35rem;
    }
    .result-correct {
        color: #16a34a;
        font-weight: 700;
    }
    .result-wrong {
        color: #dc2626;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_model_bundle(model_version: str) -> dict:
    return train_rule_model()


def close_fig(fig) -> None:
    plt.close(fig)


def advance_example() -> None:
    st.session_state.example_counter += 1


def render_grid(grid: np.ndarray, title: str, *, changed: bool = False) -> None:
    fig = plot_changed_mask(grid, title) if changed else plot_grid(grid, title)
    st.pyplot(fig, clear_figure=True, width="stretch")
    close_fig(fig)


def render_transition_lens(
    before: np.ndarray,
    after: np.ndarray,
    true_rule: str,
    model_bundle: dict,
) -> None:
    ranking = predict_rule(model_bundle, before, after)
    predicted_rule = ranking[0]["rule"]
    is_correct = predicted_rule == true_rule
    result_class = "result-correct" if is_correct else "result-wrong"
    result_text = "correct" if is_correct else "wrong"

    grid_cols = st.columns(3, gap="small")
    with grid_cols[0]:
        render_grid(before, "Before")
    with grid_cols[1]:
        render_grid(after, "After")
    with grid_cols[2]:
        render_grid(changed_cells(before, after), "Changed", changed=True)

    st.markdown(
        (
            '<div class="prediction-line">'
            f'Prediction: <span class="prediction-rule">{predicted_rule}</span> '
            f'<span style="opacity:0.7;">({ranking[0]["score"]:.2f} confidence)</span>'
            f'<div><span class="{result_class}">{result_text}</span></div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


if "example_counter" not in st.session_state:
    st.session_state.example_counter = 0

model_bundle = get_model_bundle(MODEL_VERSION)

st.title("Matrix Transformation Classifier")
st.caption(
    f"Model: RandomForestClassifier trained on {model_bundle['train_samples']} synthetic grid pairs; "
    f"held-out accuracy {model_bundle['test_accuracy']:.1%} on {model_bundle['test_samples']} examples."
)
st.button(
    "Generate example",
    type="primary",
    width="content",
    on_click=advance_example,
)

effective_seed = 13 + st.session_state.example_counter * 10_003
signature = effective_seed
if st.session_state.get("example_signature") != signature:
    st.session_state.example = generate_example(seed=effective_seed, rule="random")
    st.session_state.example_signature = signature

example = st.session_state.example
before_grid = example["before"]
after_grid = example["after"]

render_transition_lens(
    before_grid,
    after_grid,
    example["rule_label"],
    model_bundle,
)
