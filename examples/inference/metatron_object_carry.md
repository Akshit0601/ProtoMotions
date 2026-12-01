# Metatron object-carry evaluation

A multi-env test of whether Metatron (G1) can walk a path at a commanded speed
while carrying an object in one hand. Each env is one trial: the G1, fitted with
a Dex3-1 right hand, holds a cube, sphere or cylinder and walks a fixed, gently
curving path at its own sampled speed. The script writes one CSV row per env.

Only the Newton simulator is supported.

| File | Role |
|---|---|
| `scripts/eval_metatron_object_carry.py` | Runs the evaluation and writes the CSV |
| `examples/inference/metatron_object_carry_config.py` | Experiment config (`CarryExperiment`): mass range, shapes, speed range, number of envs, path, protocol |
| `examples/inference/metatron_object_carry.py` | Grasp loading, object scenes, the control that builds the model's inputs, and the inference hook |
| `scripts/search_dex3_grasp.py` | Grasp search that produces `results/object_carry/dex3_grasp.json` |
| `protomotions/data/assets/mjcf/g1_dex3_markers.xml` | G1 + Dex3 model used for physics |

## What the model is given

Only these inputs. Style and scene-box tokens stay masked, and the object is
never shown to the model.

- **Global targets:** torso XY position and heading at the path waypoints. Deadlines follow from the env's speed. These are hidden until the walk starts.
- **Local target ("stay upright, holding the object"):**
  - the torso at standing height and level;
  - the right hand at its shape's grasp pose, position and orientation (palm up), computed by forward kinematics from the saved arm configuration.

  The left arm is free.
- **Steering velocity:** the env's speed, toward the current waypoint. Before the walk starts it is zero but still shown, meaning "stand still".
- **Proprioception and its history**, unchanged.

## Robot: G1 to the policy, G1 + Dex3 in physics

Metatron was trained on the 29-DoF G1, whose hands are fingerless rubber
markers. In this test Newton simulates `g1_dex3_markers.xml` instead:
- the same G1 body;
- Dex3-1 hands in place of the rubber hands (7 finger joints per hand);
- the policy's `left/right_rubber_hand` marker bodies, kept at the same place on the wrist.

Newton's articulation view selects the robot config's 29 joints and bodies by
name, so the policy's observations and actions are unchanged. The 14 finger
joints are *hidden joints*:
- PD-held at targets the eval script sets, never observed by the policy.
- Gains are Dex3's, from `protomotions/robot_configs/g1_dex3.py`.
- The right-hand fingers close to the grasp found for the env's shape; the left hand stays open.

The simulator options behind this are generic:
- `simulator.asset_override`: the model to load for physics.
- `simulator.hidden_joint_control`: regex → gains for the extra joints.
- `sim.set_hidden_joint_targets(targets, env_ids=None)`: set their targets.
- `sim.hidden_joint_names`: their names, in target order.

On reset, hidden joints are put at their current targets. Only built-in PD
control is supported.

Nothing holds the object except finger and palm contact. There is no weld.

## Objects and grasps

Sizes are fixed, one per shape. Within a run, only mass and speed vary.

| Shape | Size |
|---|---|
| Cube | 10 cm edge |
| Sphere | 6 cm radius |
| Cylinder | 5 cm radius × 15 cm |

### How the grasp search works

`scripts/search_dex3_grasp.py` tests grasps with the robot's base fixed:
1. The object is placed in the right palm (palm up, in front of the chest) and the fingers close.
2. The object is released.
3. The arm is shaken with growing amplitude to mimic walking.

A candidate "holds" a mass if:
- the object never slips more than 2 cm;
- it survives at least 4 m/s² at the palm;
- the arm can still follow its shake targets. This rules out objects wedged against the body.

For each shape, the best candidate goes into `results/object_carry/dex3_grasp.json`. It contains:
- the right arm and finger joint targets;
- the joint values the arm and hand settled at;
- the object's position in the `right_hand_palm_link` frame;
- per-mass results.

### Search results

| Shape | Arm (shoulder pitch / elbow / wrist roll) | Holds (kg) | Survived palm acceleration |
|---|---|---|---|
| Cube | −0.8 / 0.9 / 1.57 | 0.2, 0.5 | 6.8, 5.6 m/s² |
| Sphere | −0.8 / 0.9 / 1.95 | 0.2, 0.5 | 6.6, 5.3 m/s² (1.0 kg: 2.1) |
| Cylinder | −0.6 / 1.0 / 1.57 | 0.2, 0.5, 1.0 | 6.5, 5.3, 5.0 m/s² |

No shape holds 2 kg. The Dex3 finger motors are rated at about 1.4 Nm.

To rerun the search, for example with other masses:

```bash
python scripts/search_dex3_grasp.py --shapes cube sphere cylinder --masses 0.2,0.5,1.0,2.0
```

## Protocol (per env, episode seconds; config `grasp`)

| Phase | Default time | What happens |
|---|---|---|
| reach | 0 – 2.0 s | Fingers open. The local target brings the right hand to the grasp pose. The object rests on the ground 1 m to the robot's left. |
| close | 2.0 – 2.8 s | The object is pinned at its grasp position in the palm (placed again every step, moving with the hand). The finger targets ramp from open to the grasp. |
| settle | 2.8 – 3.6 s | The object is released and held by the fingers alone. The robot keeps standing. |
| carry | 3.6 s → end | The path starts from the robot's current pose and the velocity command switches on. |

**Path:** about 12 m, in the robot's frame at release. It runs 3 m straight, then
curves gently left, ending about 35° left. A waypoint counts as reached within
0.4 m.

**Duration:** the run lasts until every env could have finished, capped at
`max_seconds`:

> longest path time × `time_slack` (1.5) + `hold_seconds` (2 s)

## Running

From the ProtoMotions root, in the Newton venv:

```bash
python scripts/eval_metatron_object_carry.py --simulator newton --headless \
    --checkpoint data/pretrained_models/metatron/G1/inference_last.ckpt
```

The defaults are 96 envs, shapes assigned round-robin, mass 0.1–1.0 kg and
speed 0.4–1.4 m/s. Override any config field with `--set`:
- ranges as `low,high`;
- shape lists as `cube,sphere`;
- nested fields with a dot, e.g. `grasp.close_seconds=1.0`.

```bash
# mass sweep inside what the grasp search held for every shape
... --set num_envs=256 mass_kg=0.1,0.5

# one env, one shape, fixed mass and speed, with a per-0.1 s debug trace
... --set num_envs=1 shapes=sphere mass_kg=0.3,0.3 speed_mps=0.8,0.8 --debug-env 0
```

Other flags:
- `--progress-s N`: progress print interval.
- `--debug-env E`: prints, every 0.1 s, env E's phase, slip, hand height, palm-up and object height.

**On a small machine** (for example a 14 GB laptop), torch.compile starts one
compile worker per CPU core, and they can exhaust RAM. Cap both:

```bash
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
    env TORCHINDUCTOR_COMPILE_THREADS=1 \
    python scripts/eval_metatron_object_carry.py ... > carry.log 2>&1
```

## Output

The script writes:
- `output_csv` (default `results/object_carry/carry_eval.csv`), one row per env;
- a `.json` beside it with the full experiment config, the grasps and the run duration;
- a printed summary by shape, speed band and mass band.

Times are seconds after release; a negative value means before the walk started.

| Column | Meaning |
|---|---|
| `env_id`, `shape`, `size_m`, `height_m`, `mass_kg`, `cmd_speed_mps` | The trial. `size_m` is the cube edge, sphere radius or cylinder radius. |
| `mass_held_in_search` | Whether the grasp search held this mass for this shape. |
| `tracking_error_mean_m` / `_max_m` | Torso XY distance to the path polyline. Scored over steps after release, not recovering from a fall, until the goal. |
| `heading_error_mean_deg` / `_max_deg` | \|torso yaw − heading of the current path segment\|. Same steps. |
| `speed_mean_mps`, `speed_error_mean_mps` | Measured torso speed over a 1 s window, and its absolute error against the command. |
| `waypoints_reached`, `num_waypoints`, `reached_goal`, `time_to_goal_s` | Progress along the path. |
| `fell`, `num_falls`, `first_fall_s` | Get-up recovery triggered, or the env was reset. |
| `object_dropped`, `drop_time_s` | The object's centre moved more than `drop_distance_m` (0.10 m) from its grasp position in the hand, counted from release on. |
| `slip_max_m` | The largest such distance while the object was still held. |
| `palm_up_mean` | Mean world-z of the palm normal while carrying (1 = straight up). |
| `env_reset`, `scored_seconds` | Whether the env was reset mid-run, and how long it was scored. |

## Smoke test (3 envs, 0.3 kg, 0.8 m/s, run cut to 12 s)

| Shape | Dropped | Max slip in hand | Tracking error (mean / max) | Heading error | Palm-up |
|---|---|---|---|---|---|
| Cube | no | 2.9 cm | 0.076 / 0.33 m | 11.8° | 0.70 |
| Sphere | yes, 2.9 s after release | — | 0.071 / 0.32 m | 11.5° | 0.69 |
| Cylinder | no | 1.7 cm | 0.028 / 0.09 m | 4.4° | 0.57 |

There were no falls. No env reached the goal because the 12 s cap stopped the
run at about 6.7 m of the 12 m path.

## Known limitations

- **The palm is only partly turned up.** The grasps hold only when the palm faces up (target about 0.9). Metatron reaches about 0.7 while walking, so objects slowly slip, and the sphere, which has nothing to stop it rolling, drops first. Setting `carry.hand_rotation=false` conditions the hand position only.
- **The grasp search held each shape's mass with the base fixed.** Walking adds the policy's own hand motion, so `mass_held_in_search` is an upper bound on what should survive, not a guarantee.
- **The hand sags when the object is released.** The policy is not told about the extra load, so the hand drops about 9 cm and then recovers.
- **Every Newton world holds all three shapes.** Newton's MuJoCo solver needs every world to have the same shape types. The env's own shape is the active one; the other two are small decoys parked 30 m away.
- **The physics hand is heavier than the trained one.** The Dex3 hand weighs about 0.45 kg more than the rubber hand the policy was trained with.
