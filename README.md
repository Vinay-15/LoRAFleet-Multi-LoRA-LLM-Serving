# LoRAFleet: Multi-LoRA LLM Serving at Data-Center Scale

CSCI 5253 project. LoRAFleet serves many LoRA adapters of one base model (Qwen2.5-1.5B-Instruct) from shared vLLM replicas, places an adapter-aware router in front of them, and measures throughput and latency as the number of adapters grows.

```
tracegen ──▶ Kafka trace.<id> ──▶ client ──▶ router ──▶ vLLM replica 0 / 1 (LoRA on)
   (seeded,      (replayed from     (streams,    │  ▲
    Poisson,      offset 0 for       measures     ▼  │ Redis: adapter registry, shadow LRU
    uniform/zipf) every run)         TTFT/E2E)       │ of GPU slots, in-flight, live counters
                                        │
                                        ▼
                     Kafka results ──▶ sink ──▶ Parquet ──▶ Spark ──▶ summary.csv + charts
   scraper: vLLM /metrics + nvidia-smi every 1 s ──▶ Parquet ─┘
```

| Component | Technology | Where in the repo |
|---|---|---|
| Serving | vLLM with `--enable-lora`, Apptainer `--nv` | `slurm/common.sh: start_vllm` |
| Adapters | PEFT LoRA rank 16 on q/v: the team's trained `customer_support` + `text_to_sql`, plus 100 random adapters cloned from `test_adapter`'s layout | `adapters/` |
| Router | FastAPI, policies `aware`, `round_robin`, `random` | `lorafleet/router.py` |
| Registry and live metrics | Redis | router + client |
| Request and result streams | Kafka (KRaft, single broker) | `lorafleet/bus.py`, `tracegen.py`, `client.py`, `sink.py` |
| Analysis | PySpark | `lorafleet/analysis/spark_metrics.py`, `charts.py` |
| Packaging | Docker image → Apptainer `.sif` | `docker/Dockerfile`, `scripts/setup_alpine.sh` |
| Orchestration | Slurm on Alpine; Kubernetes (minikube) for the CPU demo | `slurm/`, `k8s/` |

## Experiments

| Exp | Question | Script | Varies |
|---|---|---|---|
| E1 | RQ1/H1: adapter scaling | `exp_single.sbatch` | active adapters 1, 8, 32, 100 × 2 rates (GPU slots = 8) |
| E2 | RQ2: GPU adapter slots | `exp_single.sbatch` | `--max-loras` 2, 8, 16 (32 adapters, replays the E1 trace) |
| E3 | RQ4 baseline: skew | `exp_single.sbatch` | uniform vs Zipf, 1 replica |
| E4 | RQ3/RQ4/H2: routing | `exp_routing.sbatch` | random / round-robin / aware × uniform / Zipf, 2 replicas |
| E5 | H3: trained vs random | `exp_single.sbatch` | 2 trained (customer_support, text_to_sql) vs 2 random adapters, identical trace |

Every run records one row per request with TTFT, end-to-end latency, tokens, replica and an estimated adapter swap.

**Adapter swaps are estimated.** vLLM does not report per request whether it had to load an adapter. The router keeps a shadow LRU of each replica's `max_loras` GPU slots in Redis. Because vLLM reorders requests when batching, this is an estimate, and the report should call it one.

## Runbook (2 days)

GPU jobs use the settings the team already ran successfully on Alpine: `--partition=aa100 --qos=gpu-testing --gres=gpu:a100_3g.20gb:1` (20 GB MIG slice, 1 h). The CPU smoke test uses `--partition=atesting --qos=testing`; the header of `slurm/smoke_cpu.sbatch` has a MIG fallback if that partition isn't available to you. Run `module load slurm/alpine` on the login node before `sbatch`.

### Day 1

```bash
# 0. Put the repo on Alpine (projects space), e.g.
cd /projects/$USER && git clone <your-repo-url> lorafleet && cd lorafleet

# 1. Set EXISTING_MODEL_DIR in config.sh to your Qwen2.5-1.5B-Instruct folder (read-only use)
# 2. One-time setup on a compile node (about 30-45 min; the vLLM image pull is the slow part).
#    It also installs the adapters: the team's trained ones + 100 random ones (no GPU, no training).
acompile --ntasks=4 --time=02:00:00
bash scripts/setup_alpine.sh
exit

# 3. Smoke test on CPU with mock backends (about 10 min, no GPU).
#    It proves Kafka, Redis, router, client, sink, scraper and Spark all work on Alpine.
sbatch slurm/smoke_cpu.sbatch
tail -f lf-smoke-*.out        # expect "[client] done: ok=..." for 6 runs, then a Spark table

# 4. GPU experiments (each fits in the 1-hour testing limit)
sbatch slurm/exp_single.sbatch      # E1, E3, E5, E2
sbatch slurm/exp_routing.sbatch     # E4
```

While the GPU jobs queue, prepare the Kubernetes demo on your laptop (below).

### Day 2
- Look at `$LF_DATA/store/analysis/summary.csv` and `charts/*.png` (`LF_DATA=/scratch/alpine/$USER/lorafleet`). Copy them to your laptop with `scp` or OnDemand.
- If a run looks saturated (p95 in the tens of seconds, rising through the run), lower the rate and re-submit, for example `RATE=8 RATES="4 8" sbatch slurm/exp_single.sbatch`. Charts keep only the latest job for each configuration.
- Build the slides and report from the charts. Record the demo video: Kubernetes demo plus `tail -f` of an Alpine run.

### Useful knobs (environment variables at `sbatch` time)
`RATE`, `RATES`, `DURATION` (s per run, default 60), `MAX_LORAS`, `E1_COUNTS`, `E2_SLOTS`, `N_MID`, `GPU_MEM`, `MAX_TOKENS`.
For 2 full A100s in E4: `sbatch --partition=aa100 --qos=normal --gres=gpu:2 --time=01:00:00 slurm/exp_routing.sbatch`. Each replica then gets its own GPU, and the rate doubles.

## Live demo for the video
`scripts/demo_live.sh` brings the system up one labeled step at a time inside an interactive GPU session:
1. Redis and Kafka
2. Two vLLM replicas with 103 adapters
3. The router and its Redis registry
4. One real request to `text_to_sql`
5. One Kafka trace replayed under each routing policy
6. Kafka topics and a sample result record
7. Live Redis counters
8. Spark analysis

Everything stays running until you press Enter. Its results go to `$LF_DATA/demo-store`, separate from the experiment results.
```bash
sinteractive --partition=aa100 --qos=gpu-testing --gres=gpu:a100_3g.20gb:1 --nodes=1 --ntasks=10 --time=01:00:00
cd <repo> && bash scripts/demo_live.sh
```

## Watching a running job
From a second terminal, attach to the job's node and start the live monitor:
```bash
squeue -u $USER                                   # find the JOBID
srun --jobid=<JOBID> --overlap --pty bash -l
cd <repo> && bash scripts/watch.sh <JOBID>
```
It refreshes every 2 s and shows:
- GPU memory and utilization
- each replica's running and waiting requests, KV-cache use, and the adapters in the current batch
- the router's in-flight count and the adapters it believes are on each GPU
- Redis counters per run
- the client's latest lines

All service logs are in `$LF_DATA/runs/<JOBID>/logs/`.

## Reusing an existing vLLM install
Existing Apptainer image: set `VLLM_SIF` in `config.sh` (for example `/projects/$USER/vllm-085.sif`, vLLM 0.8.5). It runs read-only and setup skips the pull. A Hugging Face cache model path (`.../models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/<hash>`) works too: the whole model folder is mounted read-only. Existing conda/pip install: set `VLLM_BIN` in `config.sh` to that install's `vllm` executable (for example `/projects/$USER/<env>/bin/vllm`). LoRAFleet only runs it: nothing is installed into that environment, and every cache goes to `$LF_DATA`. Setup then skips the vLLM image pull. Use a stock vLLM release. If the install is a modified vLLM from another project, leave `VLLM_BIN` empty and use the container.

## Adapters
`adapters/trained/` holds the team's adapters from github.com/shivanibhinge/DCSC_Project (`shared_adapters/`). They were trained with 10 optimizer steps on Bitext customer support and sql-create-context, and `test_adapter` is untrained. They validate the pipeline but don't claim task accuracy. `scripts/prep_adapters.sh` copies them to `$ADAPTER_DIR` and creates `rand-000`…`rand-099` with the same tensor layout (rank 16, q_proj/v_proj, fp32), so E5 compares like with like. Retraining is optional: run `INSTALL_TRAIN=1 bash scripts/setup_alpine.sh`, then `adapters/train_adapter.py` on a GPU.

## Containers
- **Kafka, Redis and vLLM** always run as Apptainer containers pulled from Docker Hub images.
- **LoRAFleet services** run from `lorafleet.sif` if it exists, otherwise from the conda env. To use the container, which is better for the "containers" requirement:
  ```bash
  # laptop (on Apple Silicon this must be built for amd64)
  docker buildx build --platform linux/amd64 -t <dockerhub-user>/lorafleet:latest -f docker/Dockerfile --push .
  # Alpine
  source config.sh && apptainer pull $SIF_DIR/lorafleet.sif docker://<dockerhub-user>/lorafleet:latest
  ```

## Kubernetes demo (laptop, CPU only)
```bash
minikube start --cpus 4 --memory 6g
minikube image build -t lorafleet:latest -f docker/Dockerfile .
kubectl apply -f k8s/lorafleet.yaml
kubectl -n lorafleet wait --for=condition=available deploy --all --timeout=180s
kubectl apply -f k8s/experiment-job.yaml
kubectl -n lorafleet logs -f job/experiment       # runs 3 policies × 2 traffic shapes, prints Spark summary
kubectl -n lorafleet port-forward svc/router 8000:8000 &
curl -s localhost:8000/stats | python -m json.tool  # live Redis registry: hot adapters per replica
```
The same flow without Kubernetes: `docker compose up -d --build redis kafka mock0 mock1 router && docker compose run --rm experiment`.

## Troubleshooting
- **Kafka will not start inside Apptainer:** read `$LF_DATA/runs/<jobid>/logs/kafka.log`. As a last resort, `LF_NO_KAFKA=1 sbatch ...` uses a file-backed bus so you still get results. Say so in the report.
- **vLLM fails at startup:** read `logs/vllm0-ml*.log`. Check `apptainer exec $SIF_DIR/vllm.sif vllm serve --help | grep lora` for the flag names in your image.
- **Out of GPU memory on the MIG slice with 2 replicas:** lower `GPU_MEM` (for example `0.35`), or `--max-model-len` in `common.sh`.
- Every job writes all service logs to `$LF_DATA/runs/<jobid>/logs/`.
