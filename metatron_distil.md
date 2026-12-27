# Distilling Metatron into a navigator

One policy for the G1 that takes raw goals and obstacle boxes and outputs the 29
joint actions. It plans and steers by itself: no planner or controller at runtime.

**Status:** the code is written and its CPU tests pass. It has not yet been run in a
simulator or trained. The smoke tests below are the first real runs.

## 1. Training pipeline

```
 random boxes + random goal  (one scene per env, Newton)
            |
            +-- TEACHER (frozen) -------------------------------------------+
            |   grid planner        path around the boxes                   |
            |   controller prompter dense torso goals, velocity, style      |
            |   Metatron            boxes hidden        --> action label ---+
            |                                                               |
            |                                                          MSE loss
            |                                                               |
            +-- STUDENT (trained) ------------------------------------------+
                raw goal + nearest 8 boxes, everything else masked
                fine-tuned Metatron copy                --> action
```

### One training step

1. **Scene and goal.** Each env gets 0-8 static boxes in a 10 x 10 m arena, fixed for
   the run. An episode (up to 1000 steps, 20 s) is either 1-5 waypoints with deadlines
   or a steering velocity, 50/50. Goals can also change mid-episode.
2. **Plan.** The planner finds a path that aims to keep the robot's centre 0.45 m from
   every box. It replans when the goal changes, the robot is over 0.5 m off the path, or
   the way ahead is blocked. Velocity paths are also refreshed every second.
3. **Label.** The existing controller prompter turns the path into Metatron's usual dense
   prompt, and frozen Metatron outputs the action to copy.
4. **Act.** The student drives 90% of episodes, the teacher 10%. The teacher labels both,
   so the student also learns to recover from its own mistakes (DAgger).
5. **Learn.** Loss = action MSE + 0.02 x a temporal smoothness term. No rewards and no
   KL term. An episode ends early after 3 s fallen or 5 s stuck.

### What each side sees

| | Teacher | Student |
|---|---|---|
| Waypoints | dense prompt along the planned path | the raw waypoints and time left |
| Velocity | dense prompt along a path that way | the raw commanded velocity |
| Boxes | hidden (the planner handles them) | nearest 8 |
| Style, posture, get-up goals | yes | hidden |
| Robot state | same | same |

### Student model

- Starts from Metatron's weights, without the training-only encoder. What is trained is
  exactly what is deployed.
- Metatron clips waypoints beyond about 1.4 m ahead or 1 m sideways. The student can read
  farther ones; closer ones look the same as before.
- Metatron's input statistics stay frozen, so `--checkpoint` is required.

### Default settings

| Setting | Value | Change with |
|---|---|---|
| Learning rate | 2e-5 | `--learning-rate` |
| Teacher-driven episodes | 10% | `--teacher-share` |
| Velocity episodes | 50% | `--velocity-share` |
| Boxes per env | 0-8 | `--max-boxes` |
| Rollout / passes over it | 32 steps / 2 | `g1_navigator.py` |

### From here to a trained policy

| Stage | Command | Continue when |
|---|---|---|
| Smoke tests | section 2 | all pass |
| Teacher check | `python scripts/check_teacher.py run` | at least 95% reach the goal, at most 2% touch a box |
| Training | section 3 | the loss flattens |
| Benchmark | `python scripts/eval_navigator.py --checkpoint results/g1_navigator/last.ckpt` | within 5 points of the teacher, at most 5% touch a box, clearly worse with boxes hidden |

**Do not start full training before the teacher check passes:** the student copies the
teacher, including its mistakes.

## 2. Smoke tests

Run from the repository root on a machine with an NVIDIA GPU, in this order. Stop at the
first failure.

### 2.0 Setup

The navigator code is not committed yet, so `git pull` will not bring it: commit and push
it, or copy the working tree over. Then, in the Newton environment:

```bash
git lfs pull                          # motion clips
python scripts/download_metatron.py   # Metatron weights and configs
pip install pytest                    # if missing

METATRON=data/pretrained_models/metatron/G1/inference_last.ckpt
CLIP=data/motion_for_trackers/g1_random_subset_tiny.pt
```

The student never imitates the clips. The teacher shows Metatron a few frames of a walking
or running clip from this file as a gait hint, and the framework needs a motion file to
start. The gait clips always come from this file, whatever `--motion-file` says.

Keep the same shell: later commands use both variables.

### 2.1 Unit tests

```bash
python -m pytest protomotions/tests/test_navigation_*.py
```

**Expect:** all pass and **none skipped**. `test_newton_worlds_do_not_share_boxes` needs
the GPU; a skip means it found none. It checks that each env has its own boxes.

### 2.2 Planned paths (CPU, no simulator)

```bash
python scripts/check_teacher.py plan --scenes 256
```

**Expect:** every line says `PASS`. Look at `output/navigator/plan_check.png`.

### 2.3 Watch the teacher (needs a display)

```bash
python protomotions/inference_agent.py --simulator newton --num-envs 1 \
  --checkpoint $METATRON --motion-file $CLIP \
  --inference-config examples/inference/metatron_navigator.py
```

**Expect:** the robot walks around the boxes to its goals. `R` resets, `Q` quits. Without
a display, skip this and use the plots from 2.4.

### 2.4 A few teacher trials (headless)

```bash
python scripts/check_teacher.py run --num-envs 8 --trials 16 --recovery-trials 8 \
  --output output/navigator_smoke
```

**Expect:** a results table, and `worst.png` in
`output/navigator_smoke/{mixed,recovery}/teacher/`. This only shows that the script works:
16 trials are too few to judge the teacher, so a `FAIL` on the percentages is not
conclusive.

### 2.5 Train for 20 iterations

```bash
python protomotions/train_agent.py --robot-name g1 --simulator newton --headless \
  --experiment-path examples/experiments/metatron/g1_navigator.py \
  --experiment-name navigator_smoke \
  --motion-file $CLIP --checkpoint $METATRON --expert-model-path $METATRON \
  --num-envs 8 --batch-size 64 --training-max-iterations 20
```

**Expect:** it finishes, the loss stays finite, and `results/navigator_smoke/last.ckpt`
exists.

**Resume check:** run it again under a new name (`--experiment-name navigator_resume`),
stop it with Ctrl+C after a few iterations, and repeat the same command. It should log
`RESUME` and carry on. A resumed run keeps its original settings and ignores new ones.

### 2.6 Load the trained checkpoint

```bash
python scripts/eval_navigator.py --checkpoint results/navigator_smoke/last.ckpt \
  --policies teacher student student_blind --sets mixed \
  --num-envs 8 --trials 8 --output output/navigator_smoke_eval
```

**Expect:** a table with three rows. The student will do badly after 20 iterations; the
point is that it loads and runs.

### If something fails

| Symptom | Likely cause |
|---|---|
| `resolved configs not found` | Metatron is not downloaded (2.0) |
| The motion clip fails to load | it is a Git LFS pointer: `git lfs pull` |
| `The navigator is a fine-tune ...` | `--checkpoint` is missing |
| `... also holds [...] from a run with other settings` | use a new `--output` folder |
| GPU out of memory | lower `--num-envs`, then `--batch-size` |

For anything else, keep the full log.

## 3. Full training

After the full teacher check passes:

```bash
python protomotions/train_agent.py --robot-name g1 --simulator newton --headless \
  --experiment-path examples/experiments/metatron/g1_navigator.py \
  --experiment-name g1_navigator \
  --motion-file $CLIP --checkpoint $METATRON --expert-model-path $METATRON \
  --num-envs 2048 --batch-size 4096 --use-wandb
```

2048 envs and batch 4096 are untested starting points: do a short run first to check
memory and speed. For the cluster, see [k8s/README.md](k8s/README.md).

**Watch:** `navigator/loss`, and `nav_student/*` against `nav_teacher/*` (the same
metrics, split by who drove the episode).

## 4. Using the trained policy

```bash
# Waypoints: x, y, deadline in seconds (robot's frame at the start: x ahead, y left)
# Boxes:     x, y, yaw in degrees, width, depth, height
NAV_WAYPOINTS="2,0,3; 4,2,6" NAV_BOXES="1.5,0.4,0,0.5,0.5,1.0" \
python protomotions/inference_agent.py --simulator newton --num-envs 1 \
  --checkpoint results/g1_navigator/last.ckpt \
  --inference-config examples/inference/metatron_navigator.py
```

To steer instead, replace `NAV_WAYPOINTS` with `NAV_VELOCITY="1.0,0.3"` (m/s ahead, left).

## 5. Where things are

| Part | File |
|---|---|
| Training recipe | `examples/experiments/metatron/g1_navigator.py` |
| Student model and agent | `protomotions/agents/supervised/navigator_model.py` |
| Goals, teacher, what each side sees | `examples/inference/metatron_navigator_control.py` |
| Controller prompter (shared with your scripts) | `examples/inference/metatron_path_prompter.py` |
| Planner, box layouts, goal sampling | `protomotions/envs/control/navigation/` |
| Per-env boxes in Newton | `protomotions/simulator/newton/static_scene.py` |
| Running a policy, benchmark trials | `examples/inference/metatron_navigator.py`, `metatron_navigator_trials.py` |

"Touching a box" in every report means a body origin within 0.1 m of a box. It is an
estimate, not a measured contact.
