"""Multi-env object-carry experiment for Metatron (scripts/eval_metatron_object_carry.py).

Every env is one trial: the G1, with a Dex3-1 right hand, holds one object in
that hand and walks a fixed, gently curving path at its own commanded speed.

The object's shape and size are fixed, one per shape, by the grasp search
(scripts/search_dex3_grasp.py -> ``grasp.file``): cube 10 cm edge, sphere 6 cm
radius, cylinder 5 cm radius x 15 cm. The file also holds, per shape, the right
arm configuration the grasp works in, the finger joint targets and where the
object sits in the palm. Per env the experiment samples (seeded, repeatable):

  - shape:  one of ``shapes`` (round-robin, so the counts are balanced)
  - mass:   uniform in ``mass_kg`` (density follows from the fixed size)
  - speed:  uniform in ``speed_mps`` (steering command and waypoint deadlines)

The fingers are not the model's: Metatron drives the 29 body joints as it was
trained to; the 14 Dex3 finger joints are simulator-only joints, PD-held at the
grasp's targets (Newton ``asset_override`` / hidden joints).

What the model is given (nothing else; scene-box tokens and style stay masked):
  - global targets:  torso XY + heading at the path waypoints, deadlines from
                     the env's speed (the same goals as metatron_waypoints_masked.py)
  - local target:    "stay upright, holding the object": torso at standing
                     height and level; the right hand at the grasp's pose
                     (position and orientation, palm up, from the saved arm
                     configuration). The left arm is free.
  - velocity:        the env's speed, toward the current waypoint
  - proprioception and its history (unchanged)

The object itself is never shown to the model. Edit the defaults below, or
override any field from the command line:
  python scripts/eval_metatron_object_carry.py ... --set num_envs=256 mass_kg=0.2,1
"""

from dataclasses import dataclass, field, fields
from typing import Tuple

SHAPES = ("cube", "sphere", "cylinder")


@dataclass
class CarryPose:
    """Local-stream posture: torso upright and level, right hand at the grasp pose."""

    torso_height_offset: float = 0.0  # m added to the standing torso height
    # Condition the right hand's orientation (palm up) as well as its position.
    hand_rotation: bool = True
    # Seconds ahead of each local slot (one constant posture goal per slot).
    slot_seconds: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5)


@dataclass
class GraspProtocol:
    """Getting the object into the hand, before the walk starts.

      0 .. reach:              fingers open; the posture goal brings the right
                               hand to the grasp pose. The object rests on the
                               ground beside the robot.
      reach .. reach + close:  the object is pinned at its grasp position in the
                               palm (re-placed every step) while the fingers
                               close to the grasp targets.
      .. + settle:             released, held by the fingers alone; standing.
      then (release):          the path starts from the robot's pose.
    """

    file: str = "results/object_carry/dex3_grasp.json"
    reach_seconds: float = 2.0
    close_seconds: float = 0.8
    settle_seconds: float = 0.8

    @property
    def pin_seconds(self) -> float:
        return self.reach_seconds

    @property
    def unpin_seconds(self) -> float:
        return self.reach_seconds + self.close_seconds

    @property
    def release_seconds(self) -> float:
        return self.unpin_seconds + self.settle_seconds


@dataclass
class CarryExperiment:
    num_envs: int = 96
    seed: int = 0

    # ---- objects (shape round-robin; size fixed by grasp.file) ----
    shapes: Tuple[str, ...] = SHAPES
    # The grasp search held the cylinder up to 1.0 kg, the cube and sphere up to
    # 0.5 kg (fixed base, shaken to ~5 m/s^2 at the palm); nothing held 2 kg.
    mass_kg: Tuple[float, float] = (0.1, 1.0)
    friction: float = 1.0

    # ---- command (sampled per env) ----
    speed_mps: Tuple[float, float] = (0.4, 1.4)

    # ---- path: fixed, robot frame at release (+x ahead, +y left), meters ----
    # ~12 m: 3 m straight, then a gentle left arc ending ~35 degrees left.
    waypoints: Tuple[Tuple[float, float], ...] = (
        (1.5, 0.0),
        (3.0, 0.0),
        (4.5, 0.1),
        (6.0, 0.35),
        (7.4, 0.8),
        (8.8, 1.4),
        (10.1, 2.2),
        (11.3, 3.1),
    )
    arrive_radius: float = 0.4

    # The run lasts until every env could finish: max(path / speed) * slack
    # + hold_seconds (the robot then holds at the last waypoint).
    time_slack: float = 1.5
    hold_seconds: float = 2.0
    max_seconds: float = 90.0

    carry: CarryPose = field(default_factory=CarryPose)
    grasp: GraspProtocol = field(default_factory=GraspProtocol)

    # ---- metrics ----
    # Object dropped: its centre is farther than this from its grasp position
    # in the palm (times are seconds after release; negative: dropped while
    # standing, before the path started).
    drop_distance_m: float = 0.10
    velocity_window_s: float = 1.0  # window for the measured speed

    output_csv: str = "results/object_carry/carry_eval.csv"

    def validate(self):
        if self.num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        if not self.shapes or any(s not in SHAPES for s in self.shapes):
            raise ValueError(f"shapes must be a non-empty subset of {SHAPES}")
        for name in ("mass_kg", "speed_mps"):
            low, high = getattr(self, name)
            if not 0 < low <= high:
                raise ValueError(f"{name} must be (low, high) with 0 < low <= high")
        if self.speed_mps[1] > 5.0:
            raise ValueError("speed_mps must stay <= 5 m/s")
        if len(self.waypoints) < 1:
            raise ValueError("waypoints must contain at least one (x, y)")
        grasp = self.grasp
        if min(grasp.reach_seconds, grasp.close_seconds, grasp.settle_seconds) <= 0:
            raise ValueError("grasp reach / close / settle seconds must be > 0")
        if self.time_slack < 1.0:
            raise ValueError("time_slack must be >= 1")
        if not self.carry.slot_seconds:
            raise ValueError("carry.slot_seconds must not be empty")
        if self.drop_distance_m <= 0:
            raise ValueError("drop_distance_m must be > 0")


def apply_cli(config: CarryExperiment, items) -> CarryExperiment:
    """``key=value`` overrides; ranges as ``low,high``, shapes as ``cube,sphere``,
    nested fields as ``grasp.close_seconds=1.0``."""
    for item in items or ():
        key, _, text = item.partition("=")
        target = config
        *path, name = key.strip().split(".")
        for part in path:
            target = getattr(target, part)
        kinds = {f.name: f for f in fields(target)}
        if name not in kinds:
            raise ValueError(f"--set: unknown field {key}")
        current = getattr(target, name)
        if isinstance(current, tuple):
            parts = [p for p in text.split(",") if p]
            value = tuple(
                p if isinstance(current[0], str) else float(p) for p in parts
            ) if current else tuple(parts)
        elif isinstance(current, bool):
            value = text.lower() in ("1", "true", "yes")
        elif isinstance(current, int):
            value = int(text)
        elif isinstance(current, float):
            value = float(text)
        else:
            value = text
        setattr(target, name, value)
    config.validate()
    return config
