#!/usr/bin/env bash
set -u

PYTHON_BIN="./venv/bin/python"
DRIVER="amyloid_sim_driver.py"
CONFIG_FLAG="--config"  # change to "" if amyloid_sim_driver.py takes the yaml as a positional arg

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Error: $PYTHON_BIN not found or not executable." >&2
    exit 1
fi

shopt -s nullglob
yaml_files=(*.yaml)

if [[ ${#yaml_files[@]} -eq 0 ]]; then
    echo "No .yaml files found in $(pwd)."
    exit 0
fi

failed=()

for cfg in "${yaml_files[@]}"; do
    echo "=========================================="
    echo "Running: $cfg"
    echo "=========================================="

    if [[ -n "$CONFIG_FLAG" ]]; then
        "$PYTHON_BIN" "$DRIVER" "$CONFIG_FLAG" "$cfg"
    else
        "$PYTHON_BIN" "$DRIVER" "$cfg"
    fi

    status=$?
    if [[ $status -ne 0 ]]; then
        echo "[FAILED] $cfg (exit code $status)" >&2
        failed+=("$cfg")
    else
        echo "[OK] $cfg"
    fi
done

echo "=========================================="
if [[ ${#failed[@]} -eq 0 ]]; then
    echo "All ${#yaml_files[@]} YAML runs completed successfully."
    exit 0
else
    echo "${#failed[@]} of ${#yaml_files[@]} YAML runs failed:" >&2
    for f in "${failed[@]}"; do
        echo "  - $f" >&2
    done
    exit 1
fi
