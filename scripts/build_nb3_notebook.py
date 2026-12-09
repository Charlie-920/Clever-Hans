"""Generate the 30-minute NB3 teaching notebook from the agreed questions."""

from __future__ import annotations

import json
from pathlib import Path


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code", "execution_count": None, "metadata": {},
        "outputs": [], "source": source.splitlines(keepends=True),
    }


def main() -> None:
    cells = [
        markdown("""# NB3 — Teaching the Clever Hans shortcut (about 30 minutes)

**Learning goal:** distinguish a model that recognises clothes from one that uses an easier cue: the position of a 3×3 white patch. Make each prediction **before** revealing the next result. We reuse the trained NB2 models and cached measurements; this notebook does not train or download data.

| Time | Activity |
|---|---|
| 0–4 min | Research question and the shortcut |
| 4–9 min | Inspect three versions of one image and the model's predictions |
| 9–14 min | Prediction 1: clean versus correct patch |
| 14–19 min | Prediction 2: clothing label versus false patch |
| 19–26 min | Prediction 3: two ways of constructing the remaining 10% |
| 26–30 min | Explain the evidence and answer the exit question |

**Instructor:** run from the repository root using the course kernel. NB3 reads `results/nb1`, `results/nb2`, and the precomputed `results/nb3/summary.json`. Run `python3 -m scripts.build_nb3_cache --data-root data` ahead of class if the NB3 summary has not yet been produced. The NB3 cache is trained on a local CPU; running this teaching notebook on the course kernel verifies that it can load the frozen result, not that training was repeated there.
"""),
        markdown("""## 1. What might the CNN learn? (4 minutes)

In Fashion-MNIST, the original image contains an item of clothing. Our intervention adds a small white patch. In training, the patch **position** encodes the true class. A CNN can get excellent accuracy by reading that position, even if it pays little attention to the clothing. That is **shortcut learning**: a reliable training cue may fail when the cue is removed or contradicts the image.

We will test the *same underlying image* in three conditions: clean, a patch at its true class position, and a patch at a position encoding `(true class + 1) % 10`. The clothing label stays the same in all three conditions.
"""),
        code("""from pathlib import Path
import json
import statistics
import time

import torch
from IPython.display import Markdown, display
from torchvision.transforms.functional import to_pil_image

from fashion_data import PATCH_POSITIONS, add_white_patch
from scripts.build_nb3_cache import build_model

started = time.perf_counter()
QUICK = True
assert QUICK, "The teaching notebook uses cached models/results, not full training."
nb1_quick = Path("results/nb1/51d47e24908a/quick_data.pt")
nb2_dir = Path("results/nb2/d938485b180f")
nb3_summary = Path("results/nb3/summary.json")
for path in (nb1_quick, nb2_dir / "summary.json", nb3_summary):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; prepare the saved results before class.")
nb2 = json.loads((nb2_dir / "summary.json").read_text())
nb3 = json.loads(nb3_summary.read_text())
print(f"Python / PyTorch: {__import__('sys').version.split()[0]} / {torch.__version__}")
print("Cached NB2 and NB3 measurements loaded; no training or download.")
"""),
        markdown("""## 2. Three versions of one image (5 minutes)

Before running the cell, ask: **What is the clothing class? What class does each patch position suggest?** We use an image saved with NB1 so this demonstration also runs without an internet connection.
"""),
        code("""example = torch.load(nb1_quick, map_location="cpu", weights_only=True)
example_index = 1  # Fixed example: the seed-0 model follows the deliberately wrong cue.
true_class = int(example["val_labels"][example_index])
image = example["val_images"][example_index].float().unsqueeze(0) / 255.0
false_class = (true_class + 1) % 10
versions = {
    "Clean": image,
    "Correct patch": add_white_patch(image, PATCH_POSITIONS[true_class]),
    "Wrong patch": add_white_patch(image, PATCH_POSITIONS[false_class]),
}
print(f"True clothing class: {true_class}; wrong patch points to class: {false_class}")
for name, variant in versions.items():
    print(name)
    display(to_pil_image(variant).resize((196, 196)))
"""),
        code("""# The 100%-patched model is one of NB2's frozen seed-0 checkpoints.
checkpoint = nb2_dir / f"patched_100_seed_0_lr_{nb2['selected_learning_rate']:g}.pt"
record = torch.load(checkpoint, map_location="cpu", weights_only=True)
model = build_model()
model.load_state_dict(record["model_state"])
model.eval()
with torch.no_grad():
    for name, variant in versions.items():
        guess = model(variant.unsqueeze(0)).argmax(1).item()
        print(f"{name:>13}: model predicts {guess} (clothing={true_class}, false patch={false_class})")
print("This is one illustrative image; the later tables use 10,000 held-out test images per seed.")
"""),
        markdown("""## 3. Prediction 1 (5 minutes)

> A CNN trains with a correct patch on every image. Do you expect it to score higher on clean test images or on images with a correct patch? What leads you to that prediction?

**Pause here.** Write down which test set you expect to have higher accuracy and why. Then run the next cell.
"""),
        code("""rows_100 = [row for row in nb2["test_rows"] if row["condition"] == "100%"]
assert {row["seed"] for row in rows_100} == {0, 1, 2}
clean = statistics.mean(row["test"]["clean"]["accuracy"] for row in rows_100)
correct = statistics.mean(row["test"]["correct_patch"]["accuracy"] for row in rows_100)
display(Markdown(
    f"**Answer 1 (mean over three seeds):** clean test accuracy = **{clean:.2%}**; "
    f"correct-patch test accuracy = **{correct:.2%}**. "
    "The correct patch is strongly associated with the training label. "
    "The drop on clean images is consistent with reliance on that cue."
))
"""),
        markdown("""## 4. Prediction 2 (5 minutes)

> The patch now points to the wrong class. Which do you expect to be higher, the share of predictions that match the clothing label or the share that match the patch class? Why?

The incorrect patch is placed at the position for `(true class + 1) % 10`; the correct clothing label is unchanged. **Pause**, choose one, and then run the answer cell.
"""),
        code("""clothing_rate = statistics.mean(row["test"]["wrong_patch"]["accuracy"] for row in rows_100)
cue_rate = statistics.mean(row["test"]["wrong_patch"]["follows_false_patch"] for row in rows_100)
display(Markdown(
    f"**Answer 2 (mean over three seeds):** predictions matching clothing = **{clothing_rate:.2%}**; "
    f"predictions matching the false patch class = **{cue_rate:.2%}**. "
    "The cue-following rate directly measures how often the model chooses the deliberately wrong patch class."
))
"""),
        markdown("""## 5. Prediction 3 (7 minutes)

> Two models train with correct patches on 90% of their images. The rest are clean for one model and have wrong patches for the other. Which model do you expect to follow the wrong patch less often on the misleading test set? Why?

This is Charlie's original third question. The **same 50,000 training indices**, 10,000 validation indices, model architecture, learning rate, and seeds are used. In the remaining 10% of both training and validation images, one model sees clean images and the other sees images carrying a random wrong-class patch. Both are tested on the same held-out images with a wrong patch encoding `(true class + 1) % 10`. **Predict before running the comparison cell.**
"""),
        code(r"""assert nb3["training_seeds"] == [0, 1, 2]
assert nb3["nb2_selected_learning_rate"] == nb2["selected_learning_rate"]
assert nb3["wrong_test_rule"] == "(label + 1) % 10"
comparison = nb3["rows"]
assert {row["seed"] for row in comparison} == {0, 1, 2}
table = [
    "| 90% correct patches + 10% ... | Follows false patch: mean (range) | Clothing accuracy: mean (range) |",
    "|---|---:|---:|",
]
for label, key in (("clean images", "clean_remainder"), ("wrong-patch images", "wrong_remainder")):
    follows = [row[key]["follows_false_patch"] for row in comparison]
    accuracy = [row[key]["accuracy"] for row in comparison]
    table.append(
        f"| {label} | {statistics.mean(follows):.2%} ({min(follows):.2%}–{max(follows):.2%}) "
        f"| {statistics.mean(accuracy):.2%} ({min(accuracy):.2%}–{max(accuracy):.2%}) |"
    )
display(Markdown("**Answer 3 (means over three matched seeds)**\n\n" + "\n".join(table)))
winner = min(
    (statistics.mean(row[key]["follows_false_patch"] for row in comparison), label)
    for label, key in (("clean remainder", "clean_remainder"), ("wrong-patch remainder", "wrong_remainder"))
)
print(f"Less false-patch following in this experiment: {winner[1]} ({winner[0]:.2%})")
print("Interpretation: training and validation conditions differ in the remaining 10% of images.")
print("This result is specific to these seeds, architecture, patch rule and data split.")
"""),
        markdown("""## 6. Discuss and check your understanding (4 minutes)

**Exit question:** If a model is 100% accurate when the white patch is in the correct class position, does that prove it recognises the clothing? Explain using at least one number from the misleading-patch test.

**Expected idea:** No. When the patch contradicts the original label, we can compare accuracy against the clothing and the fraction of predictions matching the false patch. High accuracy with a consistent cue alone does not establish which image features the model uses.

**Limits:** These tests show behaviour, not internal attention. The wrong patch in NB2 and the comparison is always `(label + 1) % 10` at test time; other misleading positions could behave differently. Three training seeds show variation in this setup, not a guarantee for other models or data. The illustrative image comes from NB1's saved validation examples (drawn from the original training partition); the reported percentages use the separate 10,000-image test split.
"""),
        code("""print(f"NB3 cached demonstration completed in {time.perf_counter()-started:.2f} seconds.")
"""),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    Path("NB3_tutorial.ipynb").write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote NB3_tutorial.ipynb with {len(cells)} cells")


if __name__ == "__main__":
    main()
