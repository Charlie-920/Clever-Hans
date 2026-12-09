# Patch overlap on the training set

The table covers 60,000 original training images. Each class has 6,000 images. A patch overlaps the foreground if any of its nine original pixels exceeds 0.1 on the 0–1 scale. This rule measures visible pixels. It does not measure model behaviour.

[Download the counts for every class and position](patch-overlap.csv)

The first ten positions are the existing class cues. Correct cues overlap the foreground in 836 of 60,000 images (1.39%).

We also screened 24 unused positions on the outer edge. Each patch fits inside the image. Its centre is at least six pixels from each class cue. Coordinates give the top-left pixel as (row, column), starting at zero.

Position (19, 25) has the lowest total overlap among these candidates. It overlaps 21,752 of 60,000 images (36.25%). The highest count for ankle boots is 5,823 of 6,000 (97.05%). The team still needs to choose the neutral position. This candidate often covers part of the item.

Run `python -m scripts.check_overlap` from the repo root with the training data in `data/`. The script writes the CSV. It uses no test images.
