"""Load Fashion-MNIST and build aligned white-patch conditions."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from torchvision.datasets.utils import download_and_extract_archive


PATCH_SIZE = 3
SPLIT_SEED = 42
PATCH_SEED = 90

# Zero-based (row, column) of each patch's top-left pixel, in class ID order.
PATCH_POSITIONS = (
    (25, 25),  # T-shirt/top
    (18, 0),   # Trouser
    (0, 25),   # Pullover
    (6, 25),   # Dress
    (25, 0),   # Coat
    (6, 0),    # Sandal
    (0, 0),    # Shirt
    (0, 12),   # Sneaker
    (0, 6),    # Bag
    (12, 0),   # Ankle boot
)

# Use the dataset authors' HTTPS mirror and torchvision's archive checksums.
FASHION_MNIST_MIRROR = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
)


def add_white_patch(image: Tensor, top_left: tuple[int, int], size: int = PATCH_SIZE) -> Tensor:
    """Return a copy of a [0, 1] image with a square of pixels set to 1."""
    if image.ndim != 3 or image.shape[0] != 1 or not image.is_floating_point():
        raise ValueError("Expected a floating-point grayscale image shaped (1, H, W)")

    row, col = top_left
    height, width = image.shape[-2:]
    if size <= 0 or row < 0 or col < 0 or row + size > height or col + size > width:
        raise ValueError("The patch must fit inside the image")

    patched = image.clone()
    patched[:, row : row + size, col : col + size] = 1.0
    return patched


class PatchedFashionMNIST(Dataset[tuple[Tensor, int]]):
    """Add a class-matched patch while keeping each clean image's index and label."""

    def __init__(self, clean: FashionMNIST) -> None:
        self.clean = clean

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        image, label = self.clean[index]
        return add_white_patch(image, PATCH_POSITIONS[label]), label


def prepare_fashion_mnist(root: str | Path) -> None:
    """Download and verify missing Fashion-MNIST archives, then extract them."""
    raw = Path(root) / "FashionMNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    for filename, checksum in FashionMNIST.resources:
        extracted = Path(filename).stem
        destination = raw / extracted
        if destination.is_file():
            continue

        with TemporaryDirectory(dir=raw) as staging:
            download_and_extract_archive(
                FASHION_MNIST_MIRROR + filename,
                staging,
                filename=filename,
                md5=checksum,
            )
            (Path(staging) / extracted).replace(destination)


def load_minimum_data(
    root: str | Path = "data", *, download: bool = False
) -> tuple[FashionMNIST, PatchedFashionMNIST, FashionMNIST]:
    """Return the clean training set, 100% patched training set, and clean test set."""
    if download:
        prepare_fashion_mnist(root)

    to_tensor = transforms.Compose(
        [transforms.PILToTensor(), transforms.ConvertImageDtype(torch.float32)]
    )
    clean_train = FashionMNIST(root, train=True, transform=to_tensor)
    clean_test = FashionMNIST(root, train=False, transform=to_tensor)
    return clean_train, PatchedFashionMNIST(clean_train), clean_test


class PatchCondition(Dataset[tuple[Tensor, int, int]]):
    """Yield (image, true label, patch class). A patch class of -1 means no class cue."""

    def __init__(
        self,
        clean: FashionMNIST,
        patch_classes: Tensor,
        *,
        neutral_position: tuple[int, int] | None = None,
    ) -> None:
        """Use one class ID per original image, or -1 for clean or neutral images.

        If a neutral position is given, every -1 entry gets a patch there.
        Coordinates are zero-based (row, column) in the original image.
        """
        if patch_classes.shape != (len(clean),) or patch_classes.dtype != torch.long:
            raise ValueError("Expected one integer patch class per original image")
        if ((patch_classes < -1) | (patch_classes >= len(PATCH_POSITIONS))).any():
            raise ValueError("Patch classes must be -1 or a Fashion-MNIST class ID")
        if neutral_position is not None:
            if neutral_position in PATCH_POSITIONS:
                raise ValueError("A neutral patch must use an unused position")
            add_white_patch(torch.zeros((1, *clean.data.shape[-2:])), neutral_position)
        self.clean = clean
        self.patch_classes = patch_classes.clone()
        self.neutral_position = neutral_position

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, index: int) -> tuple[Tensor, int, int]:
        image, label = self.clean[index]
        patch_class = int(self.patch_classes[index])
        position = PATCH_POSITIONS[patch_class] if patch_class >= 0 else self.neutral_position
        if position is not None:
            image = add_white_patch(image, position)
        return image, label, patch_class


def load_test_condition(
    clean_test: FashionMNIST,
    condition: str,
    *,
    wrong_offset: int = 1,
    neutral_position: tuple[int, int] | None = None,
) -> PatchCondition:
    """Wrap the clean test set in original order with patch class metadata.

    Pass clean, consistent, misleading, or neutral as the condition. Offsets
    1 through 9 give all misleading class cues for each image.
    """
    labels = clean_test.targets
    if condition == "consistent":
        return PatchCondition(clean_test, labels)
    if condition == "misleading":
        if not 1 <= wrong_offset < len(PATCH_POSITIONS):
            raise ValueError("The wrong offset must be between 1 and 9")
        return PatchCondition(clean_test, (labels + wrong_offset) % len(PATCH_POSITIONS))
    if condition == "neutral" and neutral_position is not None:
        return PatchCondition(clean_test, torch.full_like(labels, -1), neutral_position=neutral_position)
    if condition == "clean":
        return PatchCondition(clean_test, torch.full_like(labels, -1))
    raise ValueError("Use clean, consistent, misleading, or neutral with a position")


def training_patch_assignments(clean_train: FashionMNIST) -> dict[str, Tensor]:
    """Return NB2 split indices and the two 90% patch maps as aligned tensors.

    Index the maps by original dataset index. Wrap each map in PatchCondition
    and use train_indices or val_indices with torch.utils.data.Subset.
    """
    if len(clean_train) != 60_000:
        raise ValueError("Expected the full 60,000-image Fashion-MNIST training set")
    indices = torch.randperm(len(clean_train), generator=torch.Generator().manual_seed(SPLIT_SEED))
    train_indices, val_indices = indices.split([50_000, 10_000])

    generator = torch.Generator().manual_seed(PATCH_SEED)
    clean_remainder = clean_train.targets.clone()
    clean_remainder[train_indices[torch.randperm(50_000, generator=generator)[45_000:]]] = -1
    clean_remainder[val_indices[torch.randperm(10_000, generator=generator)[9_000:]]] = -1
    wrong_remainder = clean_train.targets.clone()
    wrong_indices = (clean_remainder == -1).nonzero(as_tuple=True)[0]
    offsets = torch.randint(1, len(PATCH_POSITIONS), (len(wrong_indices),), generator=generator)
    wrong_remainder[wrong_indices] = (wrong_remainder[wrong_indices] + offsets) % len(PATCH_POSITIONS)
    return {
        "train_indices": train_indices,
        "val_indices": val_indices,
        "clean_remainder": clean_remainder,
        "wrong_remainder": wrong_remainder,
    }
