#!/usr/bin/env bash
# Published S1/S2 campaign. Run matrixprodexp_robust.py separately for product-expansion validation.
# Usage: bash run_final_experiments.sh [preflight|main|robustness|all] [--detach|--dry-run]
# Overrides: PYTHON, DEVICE, GPUS, WORKERS, PSMNIST_WORKERS, NUM_SEEDS,
# OUT_ROOT, GRAD_CHUNK_SIZE. GPUS is a space-separated list of visible CUDA IDs.
set -Eeuo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_root"
mode="all"
mode_set=0
dry_run=0
detach=0
for arg in "$@"; do
    case "$arg" in
        preflight|main|robustness|all)
            if (( mode_set )); then
                printf 'Choose only one phase\n' >&2; exit 2
            fi
            mode="$arg"; mode_set=1 ;;
        --dry-run) dry_run=1 ;;
        --detach) detach=1 ;;
        -h|--help)
            printf '%s\n' \
                'Usage: bash run_final_experiments.sh [all|main|preflight|robustness] [--detach] [--dry-run]' \
                'Default: all phases, 20 seeds, float64; CPU on macOS, CUDA when available elsewhere.' \
                'Logging, output directories and macOS idle-sleep prevention are automatic.' \
                '--detach: run under nohup; --dry-run: print commands without running or writing files.' \
                'Overrides: PYTHON DEVICE GPUS WORKERS PSMNIST_WORKERS NUM_SEEDS OUT_ROOT GRAD_CHUNK_SIZE.'
            exit 0 ;;
        *) printf 'Unknown argument: %s (see --help)\n' "$arg" >&2; exit 2 ;;
    esac
done

if [[ -n "${PYTHON:-}" ]]; then
    python="$PYTHON"
elif command -v python >/dev/null; then
    python="python"
else
    python="python3"
fi
python="$(command -v "$python")"
workers="${WORKERS:-8}"
psmnist_workers="${PSMNIST_WORKERS:-4}"
num_seeds="${NUM_SEEDS:-20}"
device="${DEVICE:-auto}"
if [[ "$device" == auto ]]; then
    device="$("$python" -B -c 'from experiment_runtime import automatic_device; print(automatic_device())')"
fi
if [[ "$device" != cpu && "$device" != cuda && ! "$device" =~ ^cuda:[0-9]+$ ]]; then
    printf 'DEVICE must be auto, cpu, cuda, or cuda:<index>; this protocol uses float64\n' >&2
    exit 2
fi
out_root="${OUT_ROOT:-results}"
if [[ "$device" == cuda* ]]; then
    grad_chunk_size="${GRAD_CHUNK_SIZE:-16}"
else
    grad_chunk_size="${GRAD_CHUNK_SIZE:-1}"
fi
for value in "$workers" "$psmnist_workers" "$num_seeds" "$grad_chunk_size"; do
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        printf 'Worker, seed and chunk counts must be positive integers\n' >&2
        exit 2
    fi
done
cpu_scheduling=(--workers "$workers")
long_scheduling=(--workers "$psmnist_workers")
preflight_scheduling=(--workers 1)
gpu_ids=()
if [[ -n "${GPUS:-}" ]]; then
    if [[ "$device" != cuda ]]; then
        printf 'GPUS requires DEVICE=cuda\n' >&2; exit 2
    fi
    read -r -a gpu_ids <<< "$GPUS"
elif [[ "$device" == cuda ]]; then
    gpu_ids=(0)
fi
if (( ${#gpu_ids[@]} )); then
    seen_gpus=" "
    for gpu in "${gpu_ids[@]}"; do
        if [[ ! "$gpu" =~ ^(0|[1-9][0-9]*)$ || "$seen_gpus" == *" $gpu "* ]]; then
            printf 'GPUS must be distinct nonnegative visible indices\n' >&2; exit 2
        fi
        seen_gpus+="$gpu "
    done
    cpu_scheduling=(--gpus "${gpu_ids[@]}")
    long_scheduling=(--gpus "${gpu_ids[@]}")
    preflight_scheduling=(--gpus "${gpu_ids[0]}")
elif [[ "$device" == cuda* ]]; then
    cpu_scheduling=(--workers 1)
    long_scheduling=(--workers 1)
fi

# Limit both torch and NumPy/BLAS threads when parallelizing independent seeds.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1

# Validate before detaching so a missing/broken accelerator fails at the terminal.
if (( ! dry_run )); then
    validation_args=("$device")
    if (( ${#gpu_ids[@]} )); then
        validation_args+=("${gpu_ids[@]}")
    fi
    "$python" -B -c 'import sys; from experiment_runtime import execution_devices; execution_devices(sys.argv[1], [int(i) for i in sys.argv[2:]] or None, 1)' \
        "${validation_args[@]}"
    mkdir -p "$out_root/logs"
    if [[ -d "$out_root/.run_final.lock" ]]; then
        printf 'Output directory is locked: %s/.run_final.lock\nCheck run.pid and run.log; remove the empty lock directory only if its run has stopped.\n' "$out_root" >&2
        exit 1
    fi
    if (( detach )); then
        # Freeze detection and interpreter selection for the background child.
        export PYTHON="$python" DEVICE="$device" OUT_ROOT="$out_root"
        nohup env FINAL_EXPERIMENTS_BACKGROUND=1 bash "$repo_root/run_final_experiments.sh" "$mode" \
            >> "$out_root/run.log" 2>&1 < /dev/null &
        pid=$!
        printf 'Started PID %s (%s). Monitor with:\n  tail -f %q\n' "$pid" "$device" "$out_root/run.log"
        exit 0
    fi
fi

owns_lock=0
sleep_pid=""
finish() {
    local status=$?
    trap - EXIT
    printf '\n[%s] phase=%s exit=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$mode" "$status"
    if (( owns_lock )); then
        printf '%s\n' "$status" > "$out_root/run.exit"
        if [[ -n "$sleep_pid" ]]; then
            kill "$sleep_pid" 2>/dev/null || true
            wait "$sleep_pid" 2>/dev/null || true
        fi
        rmdir "$out_root/.run_final.lock"
    fi
    exit "$status"
}
trap finish EXIT
if (( ! dry_run )); then
    # mkdir is atomic: two launchers cannot write the same results concurrently.
    mkdir "$out_root/.run_final.lock"
    owns_lock=1
    printf '%s\n' "$$" > "$out_root/run.pid"
    printf 'running\n' > "$out_root/run.exit"
    if [[ "${FINAL_EXPERIMENTS_BACKGROUND:-0}" == 1 ]]; then
        exec >> "$out_root/run.log" 2>&1
    else
        exec > >(tee -a "$out_root/run.log") 2>&1
    fi
    if [[ "$(uname -s)" == Darwin ]] && command -v caffeinate >/dev/null; then
        caffeinate -i -w "$$" &
        sleep_pid=$!
    fi
fi

conditions=(plain_sgd plain_adam scalar_sgd scalar_adam multigate_sgd multigate_adam)
s2_common=(--conditions "${conditions[@]}" --ni 6 --nh 64 --no 1
    --B 64 --M 256 --iters 1200 --checkpoints 0,400,800,1200
    --lr_sgd 1e-2 --lr_adam 1e-3 --gate-bias 0 --device "$device" --threads 1
    --grad-chunk-size "$grad_chunk_size")
short_grid=(--T 120 --Bprobe 32 --n-sources 5 --lags 1,2,4,8,12,16,24,32,40)
long_grid=(--T 784 --Bprobe 16 --n-sources 5 --lags 1,2,4,8,16,32,64,128,256,512)

run() {
    local label="$1"
    shift
    printf '\n[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$label"
    printf '%q ' "$python" -u "$@"
    printf '\n'
    if (( ! dry_run )); then
        "$python" -u "$@" 2>&1 | tee -a "$out_root/logs/${label}.log"
    fi
}

preflight() {
    run regression test_regression.py
    if [[ "$device" == cuda* ]]; then
        if (( ${#gpu_ids[@]} )); then
            for gpu in "${gpu_ids[@]}"; do
                run "cuda_smoke_${gpu}" test_gpu_support.py --require-cuda --cuda-device "cuda:$gpu"
            done
        else
            run cuda_smoke test_gpu_support.py --require-cuda --cuda-device "$device"
        fi
    fi
    # Same full protocol as the main psMNIST job, not a reduced configuration.
    # This predetermined seed is included in the final aggregation and reused below.
    run s2_psmnist_seed1 s2_robust.py --tasks psmnist --seeds 1 \
        "${s2_common[@]}" "${long_grid[@]}" --grad-clip 0 "${preflight_scheduling[@]}" \
        --out "$out_root/s2_psmnist"
}

main_runs() {
    preflight
    run s1 s1_robust.py --tasks adding sinmix tailsum --models leaky scalar multigate \
        --regimes current retention --num-seeds "$num_seeds" \
        --T 80 --ni 4 --nh 64 --no 1 --Btrain 64 --Bprobe 64 --mu 1e-2 \
        --Beval 4096 --eval-batch-size 256 \
        --steps 800 --checkpoints 0,50,200,400,600,800 \
        --lags 1,2,3,4,6,8,12,16,24,32,48,64 --sources 0,8,16,24,32,40,48,56 \
        --deltas=-1,1 --device "$device" --threads 1 "${cpu_scheduling[@]}" --out "$out_root/s1"
    # AR(2) has input-independent targets and is a negative control, not a learnability test.
    run s2 s2_robust.py --tasks adding delaysum movingavg ar2 --num-seeds "$num_seeds" \
        "${s2_common[@]}" "${short_grid[@]}" --grad-clip 0 "${cpu_scheduling[@]}" \
        --out "$out_root/s2"
    # The task is label/9 regression under MSE, not standard MNIST classification.
    run s2_psmnist s2_robust.py --tasks psmnist --num-seeds "$num_seeds" \
        "${s2_common[@]}" "${long_grid[@]}" --grad-clip 0 "${long_scheduling[@]}" \
        --out "$out_root/s2_psmnist"
}

robustness_runs() {
    # Prespecified short- and long-sequence controls, with the same seeds and probes.
    run s2_clipped s2_robust.py --tasks adding --num-seeds "$num_seeds" \
        "${s2_common[@]}" "${short_grid[@]}" --grad-clip 1 "${cpu_scheduling[@]}" \
        --out "$out_root/s2_clipped"
    run s2_psmnist_clipped s2_robust.py --tasks psmnist --num-seeds "$num_seeds" \
        "${s2_common[@]}" "${long_grid[@]}" --grad-clip 1 "${long_scheduling[@]}" \
        --out "$out_root/s2_psmnist_clipped"
}

printf 'Protocol: %s float64, %s seeds, output=%s, gradient chunk=%s\n' "$device" "$num_seeds" "$out_root" "$grad_chunk_size"
printf 'Phase: %s; Python: %s\n' "$mode" "$python"
if (( ${#gpu_ids[@]} )); then
    printf 'GPU scheduling: one worker per visible GPU (%s)\n' "${gpu_ids[*]}"
elif [[ "$device" == cpu ]]; then
    printf 'CPU workers: %s (psMNIST: %s); one BLAS/torch thread per worker\n' "$workers" "$psmnist_workers"
else
    printf 'GPU scheduling: one worker on %s\n' "$device"
fi
printf 'Log: %s/run.log; PID: %s/run.pid; status: %s/run.exit\n' "$out_root" "$out_root" "$out_root"
case "$mode" in
    preflight) preflight ;;
    main) main_runs ;;
    robustness) robustness_runs ;;
    all) main_runs; robustness_runs ;;
esac
