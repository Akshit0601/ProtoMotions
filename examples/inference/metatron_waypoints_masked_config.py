"""Which goal parts metatron_waypoints_masked.py puts into the model inputs.

Edit the defaults below and rerun. Every switch maps to one part of a slot's
MLP input (see the indices in brackets). A part switched off is zeroed, and its
mask flag reads 0.

World slots feed the global-target MLP (75 inputs per slot):
  [0:3]   torso move to the waypoint   <- torso_xy (x, y), torso_height (z)
  [6:12]  torso turn                   <- torso_heading or torso_full_rotation
  [60:74] the on/off flags of the above
  [74]    seconds until the deadline   <- time_offset, time_shift

Local slots feed the local-target MLP (56 inputs per slot):
  [0:3]   torso height above the feet  <- torso_height
  [3:9]   torso tilt (level)           <- torso_rotation
  [45:55] the on/off flags of the above
  [55]    seconds until the deadline   <- time_offset, time_shift

Style token (one token, the mean of 5 frame tokens) <- style.preset, style.velocity

Velocity command token (one token: world XY velocity, turned into the robot's
heading frame, plus its on/off flag) <- velocity.enabled, velocity.speed

Scene-box tokens (2 boxes, each = its 8 corners in the robot's heading frame,
24 values, plus a visible flag) <- scene.enabled, scene.observe, scene.max_observed,
scene.sense_radius. The boxes themselves stand in the simulator either way.

The path itself (which waypoints, in which frame, at what speed) is ``path`` below.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class PathParts:
    """The waypoints to follow, in order (meters).

    frame="robot": +x = ahead of the robot at reset, +y = its left, (0, 0) = its
    torso at reset. frame="world": absolute world XY.
    The robot heads for the first waypoint; each later one becomes the target
    once the torso is within ARRIVE_RADIUS of the current one.
    """

    # 10 waypoints with exponentially growing gaps: 1 m, then x1.24 each step
    # (1.00, 1.24, 1.54, 1.92, 2.37, 2.95, 3.66, 4.54, 5.64, 7.00 m), ~32 m
    # total. Same turn profile as the 1 m path below: straight, then a gentle
    # left curve ending ~85 degrees left. Keep every gap above ARRIVE_RADIUS
    # (0.4 m), or arriving at one waypoint also reaches the next.
    # 1 m spacing: ((1.0, 0.0), (2.0, 0.0), (3.0, 0.1), (4.0, 0.3), (4.9, 0.7),
    #               (5.7, 1.3), (6.3, 2.1), (6.7, 3.0), (6.9, 4.0), (7.0, 5.0))
    # Original:    ((2.0, 0.0), (4.0, 1.5), (5.0, 4.0), (3.5, 6.0), (1.0, 6.5))
    # Zigzag (1, 0) -> (-5.65, -0.53) -> (10.18, 3.26) -> (-4.22, -3.34) ->
    # (16.02, 2.83), linearly interpolated to 10 points: the 5 corners kept,
    # 5 points added evenly along the segments, more on the longer ones.
    waypoints: Tuple[Tuple[float, float], ...] = (
        (1.00, 0.00),  # original
        (-2.33, -0.27),
        (-5.65, -0.53),  # original
        (2.26, 1.36),
        (10.18, 3.26),  # original
        (2.98, -0.04),
        (-4.22, -3.34),  # original
        (2.53, -1.28),
        (9.27, 0.77),
        (16.02, 2.83),  # original
    )
    frame: str = "robot"  # robot | world
    # Speed along the path used for the deadlines (m/s, 0 < speed <= 5):
    # each slot is due in (path distance to its waypoint) / speed seconds.
    # The C / speed-down keys still adjust it at runtime.
    speed: float = 2.5
    # Waypoints more than this many seconds ahead along the path are hidden
    # from the model (the next one is always shown). None = show every upcoming
    # waypoint from the start, up to the model's 5 slots.
    lookahead_seconds: Optional[float] = None

    def validate(self):
        if not 0 < self.speed <= 5.0:
            raise ValueError("path.speed must be in (0, 5] m/s")
        if self.lookahead_seconds is not None and self.lookahead_seconds <= 0:
            raise ValueError("path.lookahead_seconds must be positive or None")
        if self.frame not in ("robot", "world"):
            raise ValueError("path.frame must be 'robot' or 'world'")
        if not self.waypoints:
            raise ValueError("path.waypoints must contain at least one (x, y)")


@dataclass
class WorldGoalParts:
    """World (global) stream: one torso goal per visible waypoint slot."""

    enabled: bool = True  # False: all 5 world slots off (skipped by the transformer)
    torso_xy: bool = True  # reach the waypoint's spot on the ground
    torso_height: bool = False  # torso at standing height (+ height_offset) at the waypoint
    torso_heading: bool = True  # face along the path segment, any lean allowed
    torso_full_rotation: bool = False  # face along the path AND stay level (not with torso_heading)
    time_offset: bool = True  # False: the "seconds until deadline" input reads 0
    height_offset: float = 0.0  # m added to the standing torso height (torso_height only)
    time_shift: float = 0.0  # s added to every waypoint deadline (shown to the model)

    def validate(self):
        if self.torso_heading and self.torso_full_rotation:
            raise ValueError("world: choose torso_heading or torso_full_rotation, not both")
        if self.enabled and not (
            self.torso_xy or self.torso_height or self.torso_heading or self.torso_full_rotation
        ):
            raise ValueError("world: enable at least one torso part, or set enabled=False")


@dataclass
class LocalGoalParts:
    """Local (posture) stream: one torso goal per visible waypoint slot."""

    enabled: bool = True  # False: all 5 local slots off (get-up still uses them)
    torso_height: bool = True  # torso at standing height above the lowest body
    torso_rotation: bool = True  # torso level (no lean); heading is never in this stream
    time_offset: bool = True  # False: the "seconds until deadline" input reads 0
    height_offset: float = 0.0  # m added to the standing (upright) torso height
    time_shift: float = 0.0  # s added to the matching waypoint's deadline

    def validate(self):
        if self.enabled and not (self.torso_height or self.torso_rotation):
            raise ValueError("local: enable at least one torso part, or set enabled=False")


@dataclass
class StyleParts:
    """Style token: 5 frames of a walking or running clip sliding with the clock.

    Presets (STYLE_PRESETS in metatron_waypoints.py):
      off  - style token masked (skipped by the transformer)
      walk - steady walking, ~0.86 m/s
      run  - running, ~2.2 m/s
      auto - run when PATH_SPEED >= 1.6 m/s, else walk
    """

    preset: str = "auto"
    velocity: bool = False  # include the clip's body velocities (they carry its speed)

    def validate(self):
        if self.preset not in ("off", "walk", "run", "auto"):
            raise ValueError("style.preset must be off, walk, run or auto")


@dataclass
class VelocityParts:
    """Steering velocity command: walk toward the current waypoint at a speed.

    Direction = from the torso straight to the waypoint being approached (not
    along the path), recomputed every step. Masked while getting up and once
    the last waypoint is reached. Needs a model trained with velocity commands.
    """

    enabled: bool = True  # False: velocity token masked (skipped by the transformer)
    # m/s (0 < speed <= 5). None = use path.speed, so the command matches the
    # deadlines and followF  #s the C / speed-down keys at runtime.
    speed: Optional[float] = 2.5

    def validate(self):
        if self.speed is not None and not 0 < self.speed <= 5.0:
            raise ValueError("velocity.speed must be in (0, 5] m/s or None")


@dataclass
class SceneParts:
    """A cluttered scene: static boxes of different sizes, for benchmarking the
    scene-box inputs (metatron_scene_clutter.py builds and logs it).

    Boxes are axis-aligned in the robot frame at reset (the path's frame:
    +x ahead, +y left, (0, 0) = the start). The model has 2 scene-box slots,
    so at each step it is shown the ``max_observed`` boxes nearest the pelvis
    within ``sense_radius``. The two slots share one object pose, which is
    why boxes are not rotated.

    Benchmark: run once with observe=True and once with observe=False (boxes
    still there, the model told the scene is empty) and compare the logged
    box contacts, clearance and waypoint progress.
    """

    enabled: bool = False
    observe: bool = False  # False: the scene-box tokens stay empty (baseline)
    max_observed: int = 2  # boxes shown at once, 1 or 2 (the model's capacity)
    sense_radius: float = 3.0  # m from the pelvis (XY) to a box's nearest side

    # Explicit boxes, (x, y, width_x, depth_y, height) in meters. When empty,
    # ``count`` random boxes are generated with the settings below.
    boxes: Tuple[Tuple[float, float, float, float, float], ...] = ()

    count: int = 7
    seed: int = 0  # same seed + same path = same clutter
    size_xy: Tuple[float, float] = (0.5, 0.5)  # width and depth range, m
    height: Tuple[float, float] = (1.0, 1.0)  # m (0.1 = a step, 1.0 = waist-high wall)
    spread: float = 0.3  # m: random boxes sit within this of the path (a corridor)
    start_clearance: float = 1.0  # m kept free around the start
    # m kept free on either side of the path (start -> waypoints). 0 = boxes
    # may sit on the path, so the robot has to avoid or step over them.
    path_clearance: float = 0.0
    gap: float = 0.3  # m minimum between random boxes

    contact_margin: float = 0.08  # m: a body origin this close to a box is a contact

    def validate(self):
        if self.max_observed not in (1, 2):
            raise ValueError("scene.max_observed must be 1 or 2")
        if self.spread <= 0:
            raise ValueError("scene.spread must be > 0")
        if self.sense_radius <= 0 or self.contact_margin < 0:
            raise ValueError("scene.sense_radius must be > 0 and contact_margin >= 0")
        for box in self.boxes:
            if len(box) != 5 or min(box[2:]) <= 0:
                raise ValueError("scene.boxes entries are (x, y, width, depth, height) > 0")
        if not self.boxes and self.count < 1:
            raise ValueError("scene.count must be >= 1 when scene.boxes is empty")
        for name in ("size_xy", "height"):
            low, high = getattr(self, name)
            if not 0 < low <= high:
                raise ValueError(f"scene.{name} must be (low, high) with 0 < low <= high")


@dataclass
class TraceParts:
    """Top-down PNG of the path the robot walks (path_tracer.py): the torso
    trajectory coloured by time, heading arrows, the waypoints and any scene
    boxes. Rewritten every ``save_every_seconds`` and at the end of the run."""

    output: Optional[str] = "trajectories/runner.png"  # None = no trace
    save_every_seconds: float = 2.0
    arrow_every_seconds: float = 1.0  # heading arrow spacing along the trace

    def validate(self):
        if self.output is not None and not self.output.lower().endswith(".png"):
            raise ValueError("trace.output must be a .png path or None")
        if self.save_every_seconds <= 0 or self.arrow_every_seconds <= 0:
            raise ValueError("trace intervals must be positive")


@dataclass
class GoalParts:
    path: PathParts = field(default_factory=PathParts)
    world: WorldGoalParts = field(default_factory=WorldGoalParts)
    local: LocalGoalParts = field(default_factory=LocalGoalParts)
    style: StyleParts = field(default_factory=StyleParts)
    velocity: VelocityParts = field(default_factory=VelocityParts)
    scene: SceneParts = field(default_factory=SceneParts)
    trace: TraceParts = field(default_factory=TraceParts)

    def validate(self):
        self.path.validate()
        self.world.validate()
        self.local.validate()
        self.style.validate()
        self.velocity.validate()
        self.scene.validate()
        self.trace.validate()
        if self.scene.enabled and self.path.frame != "robot":
            raise ValueError("scene boxes are placed in the robot frame; set path.frame='robot'")
