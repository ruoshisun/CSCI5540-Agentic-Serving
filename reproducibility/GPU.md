# Build and run the GPU experiments

Run from the repository root after cloning as described in the README. The
reported experiments used Linux x86-64 and one NVIDIA A800 80 GB GPU. Use a
comparable CUDA-capable NVIDIA GPU with room for the model and 48 GiB of KV
cache. The full comparisons use 64 GiB of host RAM for KV offload. The largest
sweep cell uses 128 GiB for KV offload alone, so allow additional RAM for the
server and OS. GPU 0 and port 18080 must be available. The committed workloads
contain the replay inputs needed for these commands.

## 1. Build vLLM

Install Git, Python 3.12, uv, a C/C++ toolchain (GCC/G++ 13 or newer), Rust/Cargo,
and the CUDA 12.9 Toolkit. Use an NVIDIA driver compatible with the CUDA stack.
Set `CUDA_HOME` to the toolkit directory and put its `bin` on `PATH` so that
`nvcc --version` works. The upstream
[vLLM GPU build guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/#full-build-with-compilation)
covers compiler and toolkit setup. Build in a fresh Python environment. The
saved environment freeze records the original environment and paths.

```bash
nvidia-smi
nvcc --version
uv venv --python 3.12 .venv
source .venv/bin/activate
git clone https://github.com/vllm-project/vllm.git external/vllm
git -C external/vllm checkout --detach "$(tr -d '[:space:]' < reproducibility/vllm-revision.txt)"
git -C external/vllm apply --check ../../reproducibility/vllm-local.patch
git -C external/vllm apply ../../reproducibility/vllm-local.patch
cp -R reproducibility/vllm-untracked/vllm/. external/vllm/vllm/
VLLM_TARGET_DEVICE=cuda uv pip install --torch-backend=cu129 -e external/vllm
uv pip install -r requirements-cpu.txt
CUDA_VISIBLE_DEVICES=0 python -c 'import torch, vllm; from vllm.platforms import current_platform; current_platform.import_kernels(); print(vllm.__version__, torch.__version__, torch.ones(1, device="cuda"))'
```

## 2. Download the model and run a smoke test

Request access to [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
with your Hugging Face account. The supervisor reads the model from disk in
offline mode. Use a short checkout path for Unix sockets.

```bash
hf auth login
model_dir="$PWD/external/llama-3.1-8b-instruct"
hf download meta-llama/Llama-3.1-8B-Instruct \
  --revision 0e9e39f249a16976918f6564b8830bc894c89659 --local-dir "$model_dir"

mkdir -p results
run_dir="$(mktemp -d "$PWD/results/reproduction.XXXXXXXX")"
python scripts/overnight_experiments.py --model "$model_dir" \
  --output "$run_dir/smoke" --enforce-eager --smoke-only
```

Check `$run_dir/smoke/status.json` for `"state": "complete"` and
`"activity": "smoke_passed"`. The smoke replay and metrics are under
`$run_dir/smoke/smoke/`. The run directory is unique so the commands can be repeated.

## 3. Reproduce the full comparisons and sweep

Allow several hours for these experiments. Run the commands in order using the
same environment and variables. Check each run's `status.json` for
`"state": "complete"` before continuing. The five-policy baseline first runs
the required GPU regression suite and uses its validation receipt for the full
benchmark. The prompt+decode comparison then uses the calibrated baseline policy
parameters and runs its own validation.

```bash
python scripts/overnight_experiments.py --model "$model_dir" --enforce-eager \
  --output "$run_dir/validation" --validation-only
python scripts/overnight_experiments.py --model "$model_dir" --enforce-eager \
  --output "$run_dir/prompt-only" --validation-receipt "$run_dir/validation/validation.json"
python scripts/overnight_experiments.py --model "$model_dir" --enforce-eager \
  --output "$run_dir/prompt-and-decode" --offload-mode all --telemetry aggregate \
  --offload-comparison --policies fcfs mlfq plas \
  --fixed-scheduler-config "$run_dir/prompt-only/scheduler.json"
```

Each comparison writes `comparison.csv`, per-policy `metrics.json`, and replay
logs. Generate the DRAM plan from the new full-offload run so the paths and
source checksums match the current environment.

```bash
python scripts/prepare_dram_sweep.py --after "$run_dir/prompt-and-decode" \
  --output-base "$run_dir/dram-workload" --plan "$run_dir/dram-plan.json"
python scripts/launch_dram_sweep.py --plan "$run_dir/dram-plan.json"
python scripts/dram_sweep.py --plan "$run_dir/dram-plan.json" --output "$run_dir/dram"
```

The final command runs in the foreground. Check `$run_dir/dram/status.json`
for completion and `$run_dir/dram/sweep-comparison.csv` for the nine rows.
The repository's `configs/dram_sweep_10s.json` is the default offline preview.
