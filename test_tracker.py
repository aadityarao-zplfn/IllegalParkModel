import sys
sys.path.insert(0, ".")
import numpy as np
from sort_tracker import SORTTracker, KalmanBoxTracker

# Test 1: single stationary vehicle should get one stable ID
KalmanBoxTracker._id_counter = 0
tracker = SORTTracker(max_age=3, min_hits=1, iou_threshold=0.2)
ids_seen = set()
for _ in range(10):
    tracks = tracker.update(np.array([[100, 100, 200, 200, 0.9]]))
    for t in tracks:
        ids_seen.add(t["id"])
assert len(ids_seen) == 1, f"Expected 1 unique ID, got {ids_seen}"
print(f"Stable track single vehicle: PASS  ids={ids_seen}")

# Test 2: vehicle disappears and new vehicle should get new ID
KalmanBoxTracker._id_counter = 0
tracker2 = SORTTracker(max_age=3, min_hits=1, iou_threshold=0.2)
ids_a = set()
for _ in range(5):
    tracks = tracker2.update(np.array([[100, 100, 200, 200, 0.9]]))
    for t in tracks:
        ids_a.add(t["id"])
for _ in range(10):
    tracker2.update(np.empty((0, 5)))
ids_b = set()
for _ in range(5):
    tracks = tracker2.update(np.array([[400, 400, 500, 500, 0.9]]))
    for t in tracks:
        ids_b.add(t["id"])
assert ids_a.isdisjoint(ids_b), f"Vehicle B got same ID as A: A={ids_a} B={ids_b}"
print(f"Separate tracks after gap: PASS  A={ids_a} B={ids_b}")
print("sort_tracker: ALL PASS")
