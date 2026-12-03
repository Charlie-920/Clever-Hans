# Fashion-MNIST data handoff

This guide is for Chenxi. The module uses the existing Fashion-MNIST images. Run with the repo as the working directory.

```python
import numpy as np
import torch
from torch.utils.data import Subset

from fashion_data import PatchCondition, load_minimum_data, load_test_condition

clean_train, correct_train, clean_test = load_minimum_data()
with np.load("results/data/patch-assignments.npz", allow_pickle=False) as saved:
    assignments = {key: torch.from_numpy(saved[key]) for key in saved.files}

mixed = PatchCondition(clean_train, assignments["wrong_remainder"])
train = Subset(mixed, assignments["train_indices"].tolist())
validation = Subset(mixed, assignments["val_indices"].tolist())
misleading = [
    load_test_condition(clean_test, "misleading", wrong_offset=offset)
    for offset in range(1, 10)
]
```

Use the `clean_remainder` map for the earlier 90% condition. Both maps patch 45,000 training images and 9,000 validation images with the correct cue. They share the same remaining images. The wrong map puts a random wrong class cue on each of those images. Split seed 42 and patch seed 90 are separate from model training seeds.

Use `load_test_condition` for `clean`, `consistent`, `misleading`, and `neutral`. Pass the team-approved `neutral_position=(row, column)` for the neutral condition. The position is still open for team review. See the [overlap table](patch-overlap.md).

Each new wrapper yields an image, its true label, and its patch class. Use the true label for training and accuracy. Use the patch class for the cue-following rate. A patch class of -1 marks a clean or neutral image. The original loader still returns image and label pairs.

`training_patch_assignments(clean_train)` regenerates all four arrays. The saved maps use the original dataset indices. Use the saved split indices with the maps to reproduce the assignment exactly.

Codex checked 120,000 test variants against the raw test pixels. Codex also checked the saved arrays and matched the earlier NB2 split and clean mask. The checks ran in a fresh local Jupyter kernel. The course kernel check and teammate review are pending.
