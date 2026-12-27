# The Metatron navigator on NRP Nautilus

`navigator-train.yaml` is one Job with three modes: `check` (is the teacher good
enough?), `train` and `eval`. Code comes from Git, results go to an S3 bucket, and no
volume is needed. `navigator_job.sh` is what runs in the pod.

## Set up once

1. **Namespace.** The files use `shi-group-ece-advanced`, which is shared: touch only
   the jobs and secrets named `navigator-*`. This should print `yes`:

   ```bash
   kubectl -n shi-group-ece-advanced auth can-i create jobs
   ```

2. **Bucket.** Choose the name, and change `BUCKET` in the YAML if it differs:

   ```bash
   rclone mkdir nautilus-s3:shi-group-metatron
   ```

3. **S3 keys**, from <https://nrp.ai/s3token/>, for the west pool. They go in a Secret,
   never in the YAML: everyone on the cluster can read Job specs.

   ```bash
   read -rp "Access key: " A; read -rsp "Secret key: " B; echo
   kubectl -n shi-group-ece-advanced create secret generic navigator-s3 \
     --from-literal=access-key="$A" --from-literal=secret-key="$B"; unset A B
   ```

   For W&B, add a secret `navigator-wandb` with the key `api-key` the same way
   (optional). Other members of the namespace can read its Secrets, so these keys are
   not private from them.

4. **Code.** The pod clones a public GitHub repository, so commit and push first, then
   put that commit in `GIT_REF`.

## Run

Every job needs its own `metadata.name`. Edit the lines marked `set`, then:

```bash
kubectl apply -f k8s/navigator-train.yaml
kubectl -n shi-group-ece-advanced logs -f job/<NAME>
```

| Step | `MODE` | Settings | Continue when |
|---|---|---|---|
| 1. Teacher check | `check` | `NUM_ENVS` 250 | the log ends with `TEACHER CHECK PASSED` |
| 2. Speed test | `train` | `EXPERIMENT` navigator_speed, `NUM_ENVS` 1024, `BATCH_SIZE` 2048, `ITERATIONS` 100 | it fits, and GPU use is over 40% |
| 3. Training | `train` | `EXPERIMENT` g1_navigator, `ITERATIONS` from the speed test | it finishes |
| 4. Benchmark | `eval` | `NUM_ENVS` 250, same `EXPERIMENT` | |

After steps 1 and 2, compare actual use with the requests on
[Grafana](https://grafana.nrp-nautilus.io) and correct the YAML. NRP wants GPU above 40%,
CPU at 20-200% and memory at 20-150% of the request, and limits within 20% of requests.
If the GPU is underused in training, raise `NUM_ENVS`.

**Training ends after `ITERATIONS`.** NRP requires jobs to end on their own. Pick the
number for the time you want: the speed test's log shows how long an iteration takes.

**Resuming.** Checkpoints are uploaded every 10 minutes. A replaced pod, or a new job with
the same `EXPERIMENT`, continues from the last one **with its original settings**:
changing `ITERATIONS` or `NUM_ENVS` has no effect. Use a new `EXPERIMENT` for new settings.

## Results

```bash
rclone copy nautilus-s3:shi-group-metatron/teacher_check output/check
rclone copy nautilus-s3:shi-group-metatron/results/g1_navigator results/g1_navigator \
  --exclude "epoch_*.ckpt"
```

Benchmarks are in `eval/<EXPERIMENT>/`. Delete finished jobs
(`kubectl -n shi-group-ece-advanced delete job <NAME>`; they also go by themselves after 2 days) and
data you no longer need.
