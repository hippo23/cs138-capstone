import argparse
from ctypes import ArgumentError
import os
import sys
import time
import nibabel as nib
import numpy as np
import yaml
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from amyloid_sim_class import AmyloidSimulation

try:
    import cupy as _cp

    _cp.random.seed(24)
except ImportError:
    _cp = np


def amyloid_simulation_driver(args):
    """
    Loads data, sets up, runs, and visualizes the amyloid simulation
    based on command-line arguments.

    Parameters:
    args (argparse.Namespace): Parsed command-line arguments.
    """

    print("--- Starting Amyloid Simulation Driver ---")

    if not args.wm_path:
        print("ERROR: wm_path argument is required for a standard simulation.")
        sys.exit(1)

    print(f"Loading white matter from: {args.wm_path}")

    if not args.gm_path:
        print("ERROR: wm_path argument is required for a standard simulation.")
        sys.exit(1)

    print(f"Loading gray matter from: {args.gm_path}")

    if not args.csf_path:
        print("ERROR: wm_path argument is required for a standard simulation.")
        sys.exit(1)

    print(f"Loading cerebrospinal fluid from: {args.csf_path}")

    if not args.mask_path:
        print("ERROR: mask_path argument is required for a standard simulation.")
        sys.exit(1)

    print(f"Loading mask from: {args.mask_path}")

    if not args.fiber_path:
        print("ERROR: fiber_path argument is required for a standard simulation.")
        sys.exit(1)

    print(f"Loading mask from: {args.fiber_path}")

    if not args.seed_path:
        print("ERROR: seed_path argument is required for a standard simulation.")
        sys.exit(1)

    print(f"Loading mask from: {args.seed_path}")

    try:
        mask_img = cast(nib.Nifti1Image, nib.load(args.mask_path))
        gm_img = cast(nib.Nifti1Image, nib.load(args.gm_path))
        wm_img = cast(nib.Nifti1Image, nib.load(args.wm_path))
        csf_img = cast(nib.Nifti1Image, nib.load(args.csf_path))
        fiber_img = cast(nib.Nifti1Image, nib.load(args.fiber_path))
        seed_img = cast(nib.Nifti1Image, nib.load(args.seed_path))

    except FileNotFoundError:
        sys.exit(1)
    except ImportError as e:
        sys.exit(1)
    except Exception as e:
        import traceback

        traceback.print_exc()
        sys.exit(1)

    xp = None
    if args.use_gpu:
        xp = _cp
    else:
        xp = np

    # using the probability files and the mask (which essentially mirrors the anatomy)
    # we decide what is the most probably tissue category at each "cell" in the brain
    mask = xp.asarray(mask_img.get_fdata() > 0)
    gm = xp.asarray(gm_img.get_fdata())
    wm = xp.asarray(wm_img.get_fdata())
    csf = xp.asarray(csf_img.get_fdata())
    fiber = xp.asarray(fiber_img.get_fdata())
    fiber_mask = xp.linalg.norm(fiber, axis=-1) > 1e-6
    seed = xp.asarray(seed_img.get_fdata() > 0)

    tissue_probs = xp.stack([wm, gm, csf], axis=-1)
    tissue_max = xp.argmax(tissue_probs, axis=-1) + 1

    valid_mask = (tissue_max != 3) & mask & fiber_mask
    seed_mask = valid_mask & seed
    wm_mask = valid_mask & (tissue_max == 1)
    gm_mask = valid_mask & (tissue_max == 2)

    method = 0
    implicit_method = 0

    if args.method == "ftcs":
        print("Running method using Explicit-FTCS")
        method = 0
    elif args.method == "rk4":
        print("Running method using RK4")
        method = 1
    elif args.method == "implicit":
        method = 2
        if args.implicit_method == "jacobian":
            print("Running method using Implicit Euler: Solved Through Jacobian")
            implicit_method = 0
        elif args.implicit_method == "gauss-seidel":
            print("Running method using Implicit Euler: Solved Through Gauss-Seidel")
            implicit_method = 1
        elif args.implicit_method == "cg":
            print(
                "Running method using Implicit Euler: Solved Through Conjugate Gradient"
            )
            implicit_method = 2
        else:
            raise ArgumentError(
                "You did not enter a valid implicit method. Please choose between 'jacobian', 'gauss-siedel', or 'cg' only."
            )
    else:
        raise ArgumentError(
            "You did not enter a valid method. Please choose between 'ftcs', 'rk4', or 'implicit' only."
        )

    # Initialize Simulation
    print("Initializing simulation...")
    try:
        sim = AmyloidSimulation(
            valid_mask=valid_mask,
            fiber=fiber,
            seed_mask=seed_mask,
            wm_mask=wm_mask,
            gm_mask=gm_mask,
            wm_ext=args.wm_ext_diff,
            wm_axn=args.wm_axn_diff,
            wm_alpha=args.wm_alpha,
            gm_ext=args.gm_ext_diff,
            gm_axn=args.gm_axn_diff,
            gm_alpha=args.gm_alpha,
            max_seed_value=args.max_seed_value,
            min_seed_value=args.min_seed_value,
            target_time=args.target_time,
            gpu=args.use_gpu,
            save_frames=[
                frame for frame in args.save_frames if 0 < frame < args.target_time
            ],
        )
    except Exception as e:
        print(f"ERROR: Failed to initialize AmyloidSimulation. {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)

    # Run Simulation
    print(f"\n--- Running Simulation for {args.target_time} years ---")
    start_time = time.time()
    try:
        results, time_steps, activation_time, biomarker_results, total_run_time = (
            sim.run_simulation(
                output_freq=args.output_freq,
                method=method,
                implicit_method=implicit_method,
                biomarker_frequency=args.biomarker_frequency,
            )
        )
    except Exception as e:
        print(f"\n--- ERROR occurred during simulation run ---")
        print(e)
        import traceback

        traceback.print_exc()
        sys.exit(1)  # Exit if simulation crashes

    end_time = time.time()
    print(f"Simulation compute time: {end_time - start_time:.2f} seconds")

    # Visualize and Save Results
    if not results:
        print(
            "Simulation finished, but no results were generated (possibly 0 steps or immediate instability)."
        )
        sys.exit(0)

    print("\n--- Visualizing and Saving Results ---")
    try:
        _ = sim.visualize_results(
            results=results,
            affine=mask_img.affine,
            activation_time=activation_time,
            biomarker_results=biomarker_results,
            biomarker_frequency=args.biomarker_frequency,
            save_frames=[
                frame for frame in args.save_frames if 0 < frame < args.target_time
            ],
            total_run_time=total_run_time,
            output_path=args.output_path,
        )

    except ImportError as e:
        print(f"\nERROR during visualization/saving: Missing dependency. {e}")
    except Exception as e:
        print(f"\nERROR during visualization or saving: {e}")
        import traceback

        traceback.print_exc()

    print("\n--- Amyloid Simulation Driver Finished ---")


def load_config(yaml_path: str | Path) -> SimpleNamespace:
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    io_cfg = raw.get("io") or {}
    run_cfg = raw.get("sim_run") or {}
    core_cfg = raw.get("sim_core") or {}
    dep_cfg = raw.get("dependencies") or {}

    flat = {
        # Input/Output
        "wm_path": io_cfg.get("wm_path", None),
        "gm_path": io_cfg.get("gm_path", None),
        "csf_path": io_cfg.get("csf_path", None),
        "mask_path": io_cfg.get("mask_path", None),
        "fiber_path": io_cfg.get("fiber_path", None),
        "seed_path": io_cfg.get("seed_path", None),
        "output_path": io_cfg.get("output_path", None),
        # Simulation Run Control
        "output_freq": run_cfg.get("output_freq", 100),
        "target_time": run_cfg.get("target_time", 1),
        "min_seed_value": run_cfg.get("min_seed_value", 0.05),
        "max_seed_value": run_cfg.get("max_seed_value", 0.001),
        "save_frames": run_cfg.get("save_frames", None),
        "method": run_cfg.get("method", "ftcs"),
        "implicit_method": run_cfg.get("implicit_method", "cg"),
        "biomarker_frequency": run_cfg.get("biomarker_frequency", 0.5),
        # Simulation Core Arguments
        "wm_axn_diff": core_cfg.get("wm_axn_diff", 3.0),
        "wm_ext_diff": core_cfg.get("wm_ext_diff", 1.5),
        "wm_alpha": core_cfg.get("wm_alpha", 0.6),
        "gm_axn_diff": core_cfg.get("gm_axn_diff", 0.0),
        "gm_ext_diff": core_cfg.get("gm_ext_diff", 1.5),
        "gm_alpha": core_cfg.get("wm_alpha", 0.3),
        # Simulation Dependencies
        "use_gpu": bool(dep_cfg.get("use_gpu", False)),
    }
    return SimpleNamespace(**flat)


if __name__ == "__main__":
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = load_config(config_file)
    amyloid_simulation_driver(cfg)
