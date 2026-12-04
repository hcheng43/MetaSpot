
from pathlib import Path

import openslide
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from annotations import load_annotations


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def visualize_annotations(slide_path, xml_path, output_path):

    annotations = load_annotations(xml_path)

    with openslide.OpenSlide(str(slide_path)) as slide:
        level = slide.get_best_level_for_downsample(32)

        dimensions = slide.level_dimensions[level]
        downsample = slide.level_downsamples[level]

        image = slide.read_region(
            (0, 0), level, dimensions
        ).convert("RGB")

    fig, ax = plt.subplots(figsize=(14, 12))

    ax.imshow(image)

    for annotation in annotations:

        points = annotation["points"] / downsample
        group = annotation["group"]

        if group == "Tumor":
            color = "red"
        elif group == "Exclusion":
            color = "cyan"
        else:
            color = "yellow"

        polygon = Polygon(
            points,
            closed=True,
            fill=False,
            edgecolor=color,
            linewidth=1.5,
        )

        ax.add_patch(polygon)

    ax.set_title("CAMELYON16 - Tumor Annotation Overlay")
    ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Visualization level: {level}")
    print(f"Downsample: {downsample}")
    print(f"Image dimensions: {dimensions}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":

    visualize_annotations(
        PROJECT_ROOT / "data/raw/tumor_091.tif",
        PROJECT_ROOT / "data/annotations/tumor_091.xml",
        PROJECT_ROOT / "results/tumor_091_overlay.png",
    )
