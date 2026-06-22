"""
Smoke test for dedup_violations.dedup().
Run from the illegal-parking-mvp directory:
    python test_dedup.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from dedup_violations import dedup


def _make_crop(path: Path, base_color: tuple[int, int, int], jitter: int = 0) -> None:
    arr = np.full((64, 64, 3), np.array(base_color, dtype=np.uint8), dtype=np.uint8)
    if jitter:
        noise = np.random.randint(-jitter, jitter + 1, arr.shape)
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr, "RGB").save(str(path))


def main() -> None:
    np.random.seed(42)

    with tempfile.TemporaryDirectory() as crops_dir:
        crops = Path(crops_dir)

        # 5 near-identical crops simulating the same red truck seen under 5 track IDs
        truck_paths = []
        for i in range(5):
            p = crops / f"truck_{i}.jpg"
            _make_crop(p, (180, 30, 30), jitter=5)
            truck_paths.append(str(p))

        # 1 genuinely different crop — a blue car well away from the truck
        car_path = str(crops / "car_0.jpg")
        _make_crop(Path(car_path), (30, 30, 200), jitter=0)

        raw: list[dict] = []
        for i, cp in enumerate(truck_paths):
            raw.append({
                "track_id": 100 + i,
                "violation_type": "footpath_parking",
                "timestamp_sec": float(i * 8),
                "bbox": [200.0 + i, 300.0, 350.0 + i, 420.0],
                "frame_index": i * 200,
                "crop_path": cp,
            })
        raw.append({
            "track_id": 200,
            "violation_type": "footpath_parking",
            "timestamp_sec": 5.0,
            "bbox": [600.0, 100.0, 750.0, 220.0],
            "frame_index": 125,
            "crop_path": car_path,
        })

        print(f"Raw violations:    {len(raw)}")
        result = dedup(raw, crops_dir)
        print(f"Deduped violations: {len(result)}")
        for v in result:
            print(
                f"  track_id={v['track_id']:<4}  type={v['violation_type']:<20}"
                f"  duplicate_count={v['duplicate_count']}"
                f"  merged_track_ids={v['merged_track_ids']}"
            )

        assert len(result) == 2, f"Expected 2 groups, got {len(result)}"

        truck_group = next(v for v in result if v["duplicate_count"] > 1)
        car_group = next(v for v in result if v["track_id"] == 200)

        assert truck_group["duplicate_count"] == 5, (
            f"Expected 5 duplicates for truck group, got {truck_group['duplicate_count']}"
        )
        assert car_group["duplicate_count"] == 1, "Car should not be merged into truck group"

        print("\nAll assertions passed.")


if __name__ == "__main__":
    main()
