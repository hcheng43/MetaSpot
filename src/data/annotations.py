
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def load_annotations(xml_path):
    """Load ASAP polygon annotations in level-0 coordinates."""

    root = ET.parse(xml_path).getroot()
    annotations = []

    for annotation in root.findall(".//Annotation"):
        if annotation.get("Type") != "Polygon":
            continue

        coordinates = annotation.findall("./Coordinates/Coordinate")

        coordinates.sort(key=lambda c: int(c.get("Order", 0)))

        points = np.array(
            [
                [float(c.get("X")), float(c.get("Y"))]
                for c in coordinates
            ],
            dtype=np.float64,
        )

        if len(points) < 3:
            continue

        annotations.append(
            {
                "name": annotation.get("Name"),
                "group": annotation.get("PartOfGroup"),
                "points": points,
            }
        )

    return annotations


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]

    xml_path = (
        project_root
        / "data"
        / "annotations"
        / "tumor_091.xml"
    )

    annotations = load_annotations(xml_path)

    print(f"Total polygons: {len(annotations)}")

    for annotation in annotations:
        print(
            f"Name: {annotation['name']}, "
            f"Group: {annotation['group']}, "
            f"Points: {len(annotation['points'])}"
        )
