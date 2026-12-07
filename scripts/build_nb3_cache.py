"""Precompute the extra model needed for Charlie's third NB3 prediction.

Run once outside the classroom; NB3_tutorial.ipynb only reads the saved JSON.
The comparison keeps NB2's model, split, learning rate, training seeds and test.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from fashion_data import PatchCondition, load_minimum_data, load_test_condition


NB1_CACHE = Path("results/nb1/51d47e24908a")
NB2_CACHE = Path("results/nb2/d938485b180f")
NB3_CACHE = Path("results/nb3")
ASSIGNMENTS = Path("results/data/patch-assignments.npz")
BATCH_SIZE = 64
EPOCHS = 5
SPLIT_SEED = 42


def build_model() -> nn.Module:
    # The architecture and layer order match NB2 exactly.
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 10),
    )


class ImagesAndLabels(Dataset):
    """Give the original NB2 trainer (image, label) pairs from PatchCondition."""

    def __init__(self, condition: PatchCondition):
        self.condition = condition

    def __len__(self) -> int:
        return len(self.condition)

    def __getitem__(self, index: int):
        image, label, _patch_class = self.condition[index]
        return image, label


def loader(dataset, seed: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )


def evaluate(model: nn.Module, dataset, *, misleading: bool = False) -> dict:
    model.eval()
    right = follows = count = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for images, labels in loader(dataset, SPLIT_SEED, False):
            scores = model(images)
            guesses = scores.argmax(1)
            right += (guesses == labels).sum().item()
            if misleading:
                follows += (guesses == (labels + 1) % 10).sum().item()
            total_loss += criterion(scores, labels).item() * len(labels)
            count += len(labels)
    metrics = {"accuracy": right / count, "loss": total_loss / count}
    if misleading:
        metrics["follows_false_patch"] = follows / count
    return metrics


def train_one(training, validation, seed: int, learning_rate: float) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    train_loader = loader(training, seed, True)
    best_score = (-1.0, float("-inf"))
    best_state = None
    best_epoch = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            criterion(model(images), labels).backward()
            optimizer.step()
        metrics = evaluate(model, validation)
        history.append({"epoch": epoch, **metrics})
        score = (metrics["accuracy"], -metrics["loss"])
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        print(
            f"seed={seed} epoch={epoch}/{EPOCHS} val={metrics['accuracy']:.2%} "
            f"loss={metrics['loss']:.6f} elapsed={time.perf_counter()-started:.1f}s",
            flush=True,
        )
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_score[0],
        "best_val_loss": -best_score[1],
        "history": history,
        "training_seconds": time.perf_counter() - started,
        "model_state": best_state,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data", help="Fashion-MNIST data directory")
    parser.add_argument("--download", action="store_true", help="Download Fashion-MNIST if absent")
    args = parser.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    nb2 = json.loads((NB2_CACHE / "summary.json").read_text())
    learning_rate = float(nb2["selected_learning_rate"])
    seeds = tuple(nb2["config"]["train_seeds"])
    if nb2["config"]["split_seed"] != SPLIT_SEED or nb2["config"]["batch_size"] != BATCH_SIZE:
        raise ValueError("NB2 training configuration changed; review before running NB3")

    clean_train, _unused, clean_test = load_minimum_data(args.data_root, download=args.download)
    with np.load(ASSIGNMENTS, allow_pickle=False) as saved:
        assignments = {key: torch.from_numpy(saved[key]).long() for key in saved.files}
    split = torch.load(NB1_CACHE / "split_indices.pt", map_location="cpu", weights_only=True)
    for key in ("train_indices", "val_indices"):
        if not torch.equal(assignments[key], split[key]):
            raise ValueError(f"Charlie and NB2 disagree on {key}")
    train_ids = assignments["train_indices"].tolist()
    val_ids = assignments["val_indices"].tolist()
    for key in ("clean_remainder", "wrong_remainder"):
        patch_classes = assignments[key]
        train_correct = (patch_classes[train_ids] == clean_train.targets[train_ids]).sum().item()
        val_correct = (patch_classes[val_ids] == clean_train.targets[val_ids]).sum().item()
        if (train_correct, val_correct) != (45_000, 9_000):
            raise ValueError(f"Unexpected 90% patch allocation for {key}")

    training = Subset(
        ImagesAndLabels(PatchCondition(clean_train, assignments["wrong_remainder"])), train_ids
    )
    validation = Subset(
        ImagesAndLabels(PatchCondition(clean_train, assignments["wrong_remainder"])), val_ids
    )
    misleading_test = ImagesAndLabels(load_test_condition(clean_test, "misleading", wrong_offset=1))
    assignment_hash = hashlib.sha256(ASSIGNMENTS.read_bytes()).hexdigest()[:12]
    NB3_CACHE.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        signature = {
            "seed": seed,
            "learning_rate": learning_rate,
            "assignment_hash": assignment_hash,
            "epochs": EPOCHS,
            "nb2_config": nb2["config"],
        }
        target = NB3_CACHE / f"wrong_remainder_seed_{seed}.pt"
        if target.is_file():
            record = torch.load(target, map_location="cpu", weights_only=True)
            if record["signature"] != signature:
                raise ValueError(f"Checkpoint configuration mismatch: {target}")
            print(f"Reusing {target}", flush=True)
        else:
            record = train_one(training, validation, seed, learning_rate)
            record["signature"] = signature
            temporary = target.with_suffix(".tmp")
            torch.save(record, temporary)
            temporary.replace(target)

        new_model = build_model()
        new_model.load_state_dict(record["model_state"])
        new_metrics = evaluate(new_model, misleading_test, misleading=True)
        original_path = NB2_CACHE / f"patched_90_seed_{seed}_lr_{learning_rate:g}.pt"
        original_record = torch.load(original_path, map_location="cpu", weights_only=True)
        old_model = build_model()
        old_model.load_state_dict(original_record["model_state"])
        original_metrics = evaluate(old_model, misleading_test, misleading=True)
        saved_row = next(row for row in nb2["test_rows"] if row["condition"] == "90%" and row["seed"] == seed)
        expected = saved_row["test"]["wrong_patch"]
        for metric in ("accuracy", "follows_false_patch"):
            if abs(original_metrics[metric] - expected[metric]) > 1e-8:
                raise ValueError(f"NB2 checkpoint no longer reproduces {metric} for seed {seed}")
        rows.append({
            "seed": seed,
            "clean_remainder": original_metrics,
            "wrong_remainder": new_metrics,
            "wrong_remainder_best_epoch": record["best_epoch"],
            "wrong_remainder_validation_accuracy": record["best_val_accuracy"],
        })
        print(f"seed={seed} clean remainder={original_metrics} wrong remainder={new_metrics}", flush=True)

    result = {
        "description": "90% correct class patches plus 10% clean versus random incorrect patches",
        "training_environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "system": platform.system(),
            "architecture": platform.machine(),
            "device": "cpu",
        },
        "nb2_selected_learning_rate": learning_rate,
        "training_seeds": seeds,
        "assignment_hash": assignment_hash,
        "wrong_test_rule": "(label + 1) % 10",
        "rows": rows,
    }
    temporary = NB3_CACHE / "summary.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(NB3_CACHE / "summary.json")
    print("Saved", NB3_CACHE / "summary.json", flush=True)


if __name__ == "__main__":
    main()
