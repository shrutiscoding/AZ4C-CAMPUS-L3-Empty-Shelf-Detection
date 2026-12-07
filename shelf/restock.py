"""Part B: turn the detections into a restock list the store team can act on."""
from __future__ import annotations


def restock(detections_by_image: dict[str, list[dict]], planogram: dict[str, dict]) -> list[str]:
    """The restock list for a set of shelf photos.

    detections_by_image: {"shelf_0001.jpg": [what detect() returned for that photo], ...}
    planogram: as in data/shelves/planogram.json:
        {"shelf_0001.jpg": {"location": "Aisle 1, bay 1", "shelves": [
            {"shelf": 1, "y1": 11, "y2": 113, "sections": [{"x1": 0, "x2": 210, "product": "Cereal"}, ...]},
            ...]}}

    Count the gaps: detections with label "gap" and score >= 0.5. A gap belongs to the shelf where
    y1 <= the centre y of its box < y2, and to the section where x1 <= the centre x of its box < x2.
    For every section with at least one gap, write one line:
        "Aisle 1, bay 1, shelf 2: 3 gaps, restock Biscuits"     ("1 gap" when there is only one)
    Lines go photo by photo in planogram order, then shelf 1 (the top) first, then sections left to right.
    """
    lines: list[str] = []
    for image_name, plan in planogram.items():
        detections = detections_by_image.get(image_name, [])
        gap_centers: list[tuple[float, float]] = []
        for det in detections:
            if det.get("label") != "gap":
                continue
            score = det.get("score")
            if score is None:
                score = 1.0
            if score < 0.5:
                continue
            x1, y1, x2, y2 = det["box"]
            gap_centers.append(((x1 + x2) / 2, (y1 + y2) / 2))

        if not gap_centers:
            continue

        location = plan["location"]
        shelves = sorted(plan["shelves"], key=lambda s: (s["y1"], s["shelf"]))
        for shelf in shelves:
            sy1, sy2 = shelf["y1"], shelf["y2"]
            shelf_gaps = [cx for cx, cy in gap_centers if sy1 <= cy < sy2]
            if not shelf_gaps:
                continue

            sections = sorted(shelf["sections"], key=lambda sec: sec["x1"])
            for section in sections:
                sx1, sx2 = section["x1"], section["x2"]
                count = sum(1 for cx in shelf_gaps if sx1 <= cx < sx2)
                if count:
                    noun = "gap" if count == 1 else "gaps"
                    lines.append(
                        f"{location}, shelf {shelf['shelf']}: {count} {noun}, restock {section['product']}"
                    )

    return lines
