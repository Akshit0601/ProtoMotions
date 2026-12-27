# Training the Metatron navigator on Kubernetes

Do this only after both teacher checks pass; see the navigator runbook in
[examples/experiments/metatron/README.md](../examples/experiments/metatron/README.md).

You need a namespace, a registry the cluster can pull from, and a volume claim
of about 100 GB. Fill in `<NAMESPACE>`, `<IMAGE>` and `<PVC>` in
`navigator-train.yaml`.

1. **Image.** It holds the dependencies only, not the code:

   ```bash
   docker build -f Dockerfile.newton -t <IMAGE> .
   docker push <IMAGE>
   ```

2. **Code.** Copy the repository to `/data/ProtoMotions` on the volume, from any
   pod that mounts it. The clip must be the real file, not a Git LFS pointer
   (`git lfs pull` first).

   ```bash
   tar --exclude=.git --exclude='.venv*' --exclude=results --exclude=output -cf - . |
     kubectl -n <NAMESPACE> exec -i <POD_WITH_THE_VOLUME> -- \
       sh -c 'mkdir -p /data/ProtoMotions && tar -xf - -C /data/ProtoMotions'
   ```

3. **W&B (optional).**
   `kubectl -n <NAMESPACE> create secret generic wandb --from-literal=api-key=...`

4. **Start and watch.**

   ```bash
   kubectl apply -f k8s/navigator-train.yaml
   kubectl -n <NAMESPACE> logs -f job/g1-navigator
   ```

The full log is `/data/ProtoMotions/lepton_train.log`; checkpoints are in
`/data/ProtoMotions/results/g1_navigator/`. A restarted job resumes from
`last.ckpt` with the configs saved there, so later edits to the recipe or to its
arguments do not apply: use a new experiment name (all three places) for a
different run. If the loop gave up on a repeated error, fix it and delete
`/data/ProtoMotions/.lepton_loop_gave_up`.

For several GPUs set `NUM_GPUS` and both `nvidia.com/gpu` values. `NUM_ENVS` and
`BATCH_SIZE` are per GPU.
