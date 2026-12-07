# Data design rationale

Draft for Charlie and Shujie to review.

| Design choice | Reason | Limit |
| --- | --- | --- |
| Use a 3 × 3 patch. | The patch gives the CNN a clear cue and covers nine pixels of each 28 × 28 image. | Patch size is fixed. A smaller or larger patch could change how much the model relies on it. |
| Set the patch pixels to 1.0. | This gives every patch the same white value on the 0–1 image scale. Its position carries the class cue. | The experiment covers one patch brightness. A dimmer patch may have a different effect. |
| Put class patches at fixed edge positions. | Edge positions help limit overlap with the clothing. The assigned class patches overlap the foreground in 836 of 60,000 training images (1.39%). | Overlap depends on the true class and patch position. A misleading patch can cover more of the item than a correct patch. |
| Use the original image layout. | A flip or shift can move the patch and change the cue it gives. Leaving the layout fixed keeps the patch rule consistent. | The results cover a setup without data augmentation. |

The experiment uses Fashion-MNIST and one small CNN. It tests a fixed white patch design.

## What each test set measures

All four test conditions use the same original test images and true clothing labels. Each misleading offset gives one version per image in the same order.

| Test set | Image change | Question |
| --- | --- | --- |
| Clean | Keep the original image. | How well does the model classify clothing when the patch is absent? |
| Consistent | Add a patch at the true class position. | How accurate is the model when the patch points to the correct class? |
| Misleading | Add a patch at a different class position. | How often does the model predict the true class? How often does it predict the class indicated by the patch? |
| Neutral | Add the same patch at a position unused by any class. | How does accuracy change when a white patch gives no class cue? |

A neutral patch can still cover clothing. The lowest overall overlap among the 24 screened candidates was 36.25% at `(19, 25)`. Its overlap for ankle boots was 97.05%. These rates come from the training images. The final neutral position is pending team review. [Patch overlap report](patch-overlap.md)
