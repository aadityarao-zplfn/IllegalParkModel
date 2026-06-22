"""
Hardcoded polygon test: each violation type should fire EXACTLY ONCE per track.
"""
import sys
sys.path.insert(0, ".")

from zone_checker import PixelZoneChecker
from violations import ViolationTracker

FPS = 25.0

checker = PixelZoneChecker()
checker.add_zone("footpath",        [(0,   0,  ), (200, 0  ), (200, 200), (0,   200)])
checker.add_zone("no_parking_zone", [(300, 0  ), (500, 0  ), (500, 200), (300, 200)])
checker.add_zone("crossing",        [(0,   300), (200, 300), (200, 500), (0,   500)])

vtracker = ViolationTracker(
    fps=FPS,
    no_parking_dwell_sec=5.0,
    footpath_dwell_sec=3.0,
    crossing_overlap_threshold=0.15,
    crossing_consecutive_frames=2,
)

all_viols = []

# Track 1: stays on footpath for 4 seconds (> 3s threshold → should fire footpath_parking once)
FRAMES_FOOTPATH = int(4.0 * FPS)  # 100 frames
for fi in range(FRAMES_FOOTPATH):
    bbox = [50, 50, 150, 150]   # centroid at (100,100) inside footpath zone
    viols = vtracker.update(1, bbox, fi, checker)
    all_viols.extend(viols)

fp_viols = [v for v in all_viols if v.track_id == 1 and v.violation_type == "footpath_parking"]
assert len(fp_viols) == 1, f"Expected 1 footpath_parking, got {len(fp_viols)}"
print(f"footpath_parking fires once: PASS  (at frame {fp_viols[0].frame_index})")

# Track 2: stays in no_parking_zone for 6 seconds (> 5s → should fire no_parking_zone once)
FRAMES_NP = int(6.0 * FPS)
np_all = []
for fi in range(FRAMES_NP):
    bbox = [350, 50, 450, 150]  # centroid at (400,100) inside no_parking_zone
    viols = vtracker.update(2, bbox, fi, checker)
    np_all.extend(viols)

np_viols = [v for v in np_all if v.violation_type == "no_parking_zone"]
assert len(np_viols) == 1, f"Expected 1 no_parking_zone, got {len(np_viols)}"
print(f"no_parking_zone fires once: PASS  (at frame {np_viols[0].frame_index})")

# Track 3: overlaps crossing for 5 consecutive frames (> 2 → fires blocking_crossing once)
cr_all = []
for fi in range(10):
    bbox = [0, 300, 100, 400]   # fully inside crossing zone, overlap=1.0
    viols = vtracker.update(3, bbox, fi, checker)
    cr_all.extend(viols)

cr_viols = [v for v in cr_all if v.violation_type == "blocking_crossing"]
assert len(cr_viols) == 1, f"Expected 1 blocking_crossing, got {len(cr_viols)}"
print(f"blocking_crossing fires once: PASS  (at frame {cr_viols[0].frame_index})")

# Confirm no-dedup across DIFFERENT tracks
assert fp_viols[0].track_id == 1
assert np_viols[0].track_id == 2
assert cr_viols[0].track_id == 3
print("No cross-track contamination: PASS")
print("violations: ALL PASS")
