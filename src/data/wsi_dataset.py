from pathlib import Path
from collections import OrderedDict

import pandas as pd
import openslide
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/manifests/patches_30slides_split.parquet"


class WSIPatchDataset(Dataset):

    def __init__(self, split="train", scale="coarse", transform=None, manifest=None):
        self.manifest_path = Path(manifest).resolve() if manifest is not None else MANIFEST
        df = pd.read_parquet(
            self.manifest_path,
            filters=[("split", "==", split), ("scale", "==", scale)]
        )

        self.df = df[
            (df["split"] == split) &
            (df["scale"] == scale)
        ].reset_index(drop=True)

        if self.df.empty:
            raise ValueError(f"No patches for {split}/{scale}")

        self.labels = torch.tensor(
            self.df["label"].to_numpy(),
            dtype=torch.long
        )

        self.transform = transform or transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.slides = OrderedDict()
        self.max_open_slides = 8

    def __len__(self):
        return len(self.df)

    def _get_slide(self, path):
        path = str(path)

        if path in self.slides:
            self.slides.move_to_end(path)
            return self.slides[path]

        if len(self.slides) >= self.max_open_slides:
            _, old_slide = self.slides.popitem(last=False)
            old_slide.close()

        self.slides[path] = openslide.OpenSlide(path)
        return self.slides[path]

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        slide = self._get_slide(ROOT / row["slide_path"])

        size = int(row["patch_size"])

        image = slide.read_region(
            (int(row["x"]), int(row["y"])),
            int(row["level"]),
            (size, size)
        )

        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image).convert("RGB")
        image = self.transform(image)

        return image, self.labels[idx]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["slides"] = OrderedDict()
        return state

    def close(self):
        for slide in self.slides.values():
            slide.close()
        self.slides.clear()

    def make_sampler(self, num_samples=None):
        counts = torch.bincount(self.labels, minlength=2)

        if (counts == 0).any():
            raise ValueError("Both classes must be present")

        weights = 1.0 / counts.double()
        sample_weights = weights[self.labels]

        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=num_samples or len(self),
            replacement=True,
            generator=torch.Generator().manual_seed(42)
        )


if __name__ == "__main__":

    for scale in ["coarse", "fine"]:

        dataset = WSIPatchDataset(
            split="train",
            scale=scale
        )

        print(f"\nScale: {scale}")
        print("Total patches:", len(dataset))
        print("Class counts:", torch.bincount(dataset.labels).tolist())

        loader = DataLoader(
            dataset,
            batch_size=32,
            sampler=dataset.make_sampler(num_samples=32),
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )

        images, labels = next(iter(loader))

        assert images.shape == (32, 3, 256, 256)
        assert torch.isfinite(images).all()

        print("Batch shape:", images.shape)
        print("Batch labels:", torch.bincount(labels, minlength=2).tolist())
        print("PASS: DataLoader test")

        dataset.close()
