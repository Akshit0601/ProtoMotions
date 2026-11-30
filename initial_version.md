# G1 MaskedMimic steering: initial version results

Original (non-steering) MaskedMimic student vs the same student with a PPO-fine-tuned decoder
for velocity steering (`steering_ppo/epoch_6000.ckpt`; tracking uses
`student_with_finetuned_decoder/score_based.ckpt`, the same decoder with its command input removed).

Raw outputs: `results/finetuned_decoder_eval/`
(`steering_eval_epoch_6000.json`, `steering.log`, `tracking_fulleval.log`, `tracking_fulleval_original_student.log`).

## Steering

Newton, 480 robots: 6 speeds × 4 directions × 2 facing modes, 8 s per command, then a +90° turn.

| Metric | Original student | Fine-tuned decoder |
|---|---|---|
| Falls, steady command | 143/480 (30%) | 1% (about 5/479) |
| Falls after +90° turn | 53/459 | 1% (about 5/476) |
| Speed ratio, all | 0.09 | **0.45** (0.42 after turn) |
| Speed ratio, facing = movement | 0.08 | **0.56** |
| Heading error | 53° | **23°** (7° facing movement) |
| Source | training machine only | re-run on this machine (training machine: 0.44) |

The training machine recorded 1/480 and 2/459 falls for the fine-tuned decoder.

## Motion tracking

Newton full eval on `g1_bones_seed_mini.pt` (58 clips).

| Metric | Original student | Fine-tuned decoder |
|---|---|---|
| Success, this machine | 20/58 (34%) | 19/58 (33%) |
| Success, training machine | 21/58 | 12/58 |
| Mean position error | 11.6 cm | 12.9 cm |
| Mean max-joint error | 0.266 | 0.314 |

## Notes

- The original student's steering numbers were not re-run on this machine; its checkpoint is no longer on disk.
- Tracking with the fine-tuned decoder feeds its steering command as 0, a value it never saw in
  fine-tuning, so the tracking drop may be overstated.
- Facing different from the movement direction was never trained (phase 1 only).
- Target not met: speed ratio ≥ 0.7 with falls ≤ 5%. Slow speeds (0.5 m/s) are the weakest band.
- On MuJoCo (`--simulator mujoco`), a short manual check at a 0.5 m/s command gave only 0.1–0.17 m/s actual speed.
