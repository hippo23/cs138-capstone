#!/usr/bin/env fish

set python_bin "./venv/bin/python"
set driver "amyloid_sim_driver.py"
set config_flag --config # set to "" if amyloid_sim_driver.py takes the yaml positionally

if not test -x "$python_bin"
    echo "Error: $python_bin not found or not executable." >&2
    exit 1
end

set yaml_files *.yaml

if test (count $yaml_files) -eq 0
    echo "No .yaml files found in "(pwd)"."
    exit 0
end

set failed

for cfg in $yaml_files
    echo "=========================================="
    echo "Running: $cfg"
    echo "=========================================="

    if test -n "$config_flag"
        "$python_bin" "$driver" "$config_flag" "$cfg"
    else
        "$python_bin" "$driver" "$cfg"
    end

    set status_code $status
    if test $status_code -ne 0
        echo "[FAILED] $cfg (exit code $status_code)" >&2
        set -a failed "$cfg"
    else
        echo "[OK] $cfg"
    end
end

echo "=========================================="
set num_failed (count $failed)
set num_total (count $yaml_files)

if test $num_failed -eq 0
    echo "All $num_total YAML runs completed successfully."
    exit 0
else
    echo "$num_failed of $num_total YAML runs failed:" >&2
    for f in $failed
        echo "  - $f" >&2
    end
    exit 1
end
