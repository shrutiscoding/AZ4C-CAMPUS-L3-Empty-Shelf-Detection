"""Custom unit and integration tests for Part B (shelf.restock)."""
import json
from pathlib import Path

import pytest

from shelf import restock

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"


def _gap(x1: float, y1: float, x2: float, y2: float, score: float | None = 0.9) -> dict:
    det: dict = {"label": "gap", "box": [x1, y1, x2, y2]}
    if score is not None:
        det["score"] = score
    return det


def test_confidence_thresholds():
    plan = {
        "img.jpg": {
            "location": "Aisle 2, bay 3",
            "shelves": [
                {
                    "shelf": 1,
                    "y1": 0,
                    "y2": 100,
                    "sections": [{"x1": 0, "x2": 640, "product": "Cereal"}],
                }
            ],
        }
    }
    dets = {
        "img.jpg": [
            _gap(10, 10, 50, 90, score=0.49),   # ignored (< 0.5)
            _gap(60, 10, 100, 90, score=0.50),  # counted (>= 0.5)
            _gap(110, 10, 150, 90, score=0.51), # counted (>= 0.5)
        ]
    }
    assert restock(dets, plan) == ["Aisle 2, bay 3, shelf 1: 2 gaps, restock Cereal"]

    # Only 0.49 present -> nothing to restock
    assert restock({"img.jpg": [_gap(10, 10, 50, 90, score=0.49)]}, plan) == []


def test_missing_score_defaults_to_confident():
    plan = {
        "img.jpg": {
            "location": "Aisle 1, bay 1",
            "shelves": [
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 110,
                    "sections": [{"x1": 0, "x2": 300, "product": "Cereal"}],
                }
            ],
        }
    }
    dets = {
        "img.jpg": [
            _gap(20, 20, 76, 104, score=None),
            {"label": "Cereal", "box": [80, 20, 136, 104]},
        ]
    }
    assert restock(dets, plan) == ["Aisle 1, bay 1, shelf 1: 1 gap, restock Cereal"]


def test_multiple_gaps_in_one_section():
    plan = {
        "img.jpg": {
            "location": "Aisle 1, bay 1",
            "shelves": [
                {
                    "shelf": 1,
                    "y1": 11,
                    "y2": 153,
                    "sections": [{"x1": 0, "x2": 249, "product": "Cereal"}],
                }
            ],
        }
    }
    dets = {
        "img.jpg": [
            _gap(10, 69, 66, 153, score=0.8),
            _gap(70, 69, 126, 153, score=0.9),
            _gap(130, 69, 186, 153, score=0.95),
        ]
    }
    assert restock(dets, plan) == ["Aisle 1, bay 1, shelf 1: 3 gaps, restock Cereal"]


def test_different_sections_and_left_to_right_order():
    plan = {
        "img.jpg": {
            "location": "Aisle 3, bay 4",
            "shelves": [
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 120,
                    "sections": [
                        {"x1": 400, "x2": 640, "product": "Tea"},
                        {"x1": 0, "x2": 200, "product": "Juice"},
                        {"x1": 200, "x2": 400, "product": "Soap"},
                    ],
                }
            ],
        }
    }
    dets = {
        "img.jpg": [
            _gap(450, 40, 496, 106, score=0.9),  # Tea (rightmost)
            _gap(20, 40, 54, 118, score=0.9),    # Juice (leftmost)
            _gap(70, 40, 104, 118, score=0.9),   # Juice (leftmost)
            # Soap has 0 gaps -> omitted
        ]
    }
    assert restock(dets, plan) == [
        "Aisle 3, bay 4, shelf 1: 2 gaps, restock Juice",
        "Aisle 3, bay 4, shelf 1: 1 gap, restock Tea",
    ]


def test_different_shelves_top_to_bottom_and_planogram_image_order():
    plan = {
        "img_b.jpg": {
            "location": "Aisle 2, bay 1",
            "shelves": [
                {
                    "shelf": 2,
                    "y1": 150,
                    "y2": 280,
                    "sections": [{"x1": 0, "x2": 640, "product": "Noodles"}],
                },
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 140,
                    "sections": [{"x1": 0, "x2": 640, "product": "Biscuits"}],
                },
            ],
        },
        "img_a.jpg": {
            "location": "Aisle 1, bay 2",
            "shelves": [
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 140,
                    "sections": [{"x1": 0, "x2": 640, "product": "Soap"}],
                }
            ],
        },
    }
    # Reverse key order in detections_by_image; output must follow planogram order.
    dets = {
        "img_a.jpg": [_gap(50, 80, 96, 112)],
        "img_b.jpg": [_gap(50, 200, 110, 258), _gap(50, 60, 122, 106)],
        "extra_unlisted.jpg": [_gap(50, 50, 100, 100)],
    }
    assert restock(dets, plan) == [
        "Aisle 2, bay 1, shelf 1: 1 gap, restock Biscuits",
        "Aisle 2, bay 1, shelf 2: 1 gap, restock Noodles",
        "Aisle 1, bay 2, shelf 1: 1 gap, restock Soap",
    ]


def test_empty_and_missing_detections():
    plan = {
        "img_1.jpg": {
            "location": "Aisle 1, bay 1",
            "shelves": [
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 120,
                    "sections": [{"x1": 0, "x2": 640, "product": "Tea"}],
                }
            ],
        },
        "img_2.jpg": {
            "location": "Aisle 1, bay 2",
            "shelves": [
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 120,
                    "sections": [{"x1": 0, "x2": 640, "product": "Soap"}],
                }
            ],
        },
    }
    assert restock({}, plan) == []
    assert restock({"img_1.jpg": [], "img_2.jpg": [{"label": "Soap", "box": [10, 20, 56, 52], "score": 0.99}]}, plan) == []
    assert restock({"img_1.jpg": []}, {}) == []


def test_shelf_and_section_half_open_boundaries():
    plan = {
        "img.jpg": {
            "location": "Aisle 5, bay 2",
            "shelves": [
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 100,
                    "sections": [
                        {"x1": 0, "x2": 200, "product": "Tea"},
                        {"x1": 200, "x2": 640, "product": "Juice"},
                    ],
                },
                {
                    "shelf": 2,
                    "y1": 100,
                    "y2": 200,
                    "sections": [{"x1": 0, "x2": 640, "product": "Biscuits"}],
                },
            ],
        }
    }
    dets = {
        "img.jpg": [
            # cx = 0, cy = 10 -> on x1=0 and y1=10 (inclusive) -> shelf 1, Tea
            _gap(-10, 0, 10, 20),
            # cx = 200, cy = 50 -> on x2=200 of Tea / x1=200 of Juice -> belongs to Juice
            _gap(180, 30, 220, 70),
            # cx = 100, cy = 100 -> on y2=100 of shelf 1 / y1=100 of shelf 2 -> belongs to shelf 2
            _gap(80, 80, 120, 120),
            # cx = 640, cy = 150 -> x2=640 (exclusive) -> outside all sections
            _gap(620, 130, 660, 170),
            # cx = 100, cy = 200 -> y2=200 (exclusive) -> outside all shelves
            _gap(80, 180, 120, 220),
            # cx = 100, cy = 9 -> above shelf 1 y1=10 -> outside all shelves
            _gap(80, 0, 120, 18),
        ]
    }
    assert restock(dets, plan) == [
        "Aisle 5, bay 2, shelf 1: 1 gap, restock Tea",
        "Aisle 5, bay 2, shelf 1: 1 gap, restock Juice",
        "Aisle 5, bay 2, shelf 2: 1 gap, restock Biscuits",
    ]


def test_restock_matches_generated_ground_truth():
    if not (DATA / "labels.json").exists():
        pytest.skip("run: python data/generate.py --me <your invitation email>")
    labels = json.loads((DATA / "labels.json").read_text())
    planogram = json.loads((DATA / "planogram.json").read_text())
    expected = (DATA / "restock.txt").read_text().splitlines()
    assert restock(labels, planogram) == expected
