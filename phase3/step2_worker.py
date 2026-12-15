"""
Phase 3 - Task 1 worker.

Compiles one template once, runs several seeds, and writes one JSON line per run.
"""

import argparse
import json
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scenic

from scenic.core.distributions import RejectionException
from scenic.core.simulators import SimulationCreationError


DATA_DIR = Path(r"C:\Users\chors\Desktop\template\scenarios\data")

DEFAULT_OUTPUT = Path("runs.jsonl")
MAX_GENERATION_ITERATIONS = 2000
MAX_SIMULATION_STEPS = 1000


class WorkerMustStop(Exception):
    pass


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)


def parse_params(items):
    params = {}

    for item in items or []:
        if "=" not in item:
            raise SystemExit("--param must be NAME=VALUE")

        name, value = item.split("=", 1)
        name = name.strip()
        value = value.strip()

        try:
            value = float(value)
        except ValueError:
            pass

        params[name] = value

    return params


def safe_json(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value

    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]

    return str(value)


def position_value(position):
    if position is None:
        return None

    if hasattr(position, "x") and hasattr(position, "y"):
        values = [float(position.x), float(position.y)]

        if hasattr(position, "z"):
            values.append(float(position.z))

        return values

    try:
        return [float(v) for v in position]
    except (TypeError, ValueError):
        return str(position)


def scene_objects(scene):
    objects = []

    for i, obj in enumerate(scene.objects):
        objects.append({
            "index": i,
            "role": "ego" if obj is scene.egoObject else "actor",
            "class": type(obj).__name__,
            "blueprint": safe_json(getattr(obj, "blueprint", None)),
            "position": position_value(getattr(obj, "position", None)),
            "heading": safe_json(getattr(obj, "heading", None)),
            "speed": safe_json(getattr(obj, "speed", None)),
        })

    return objects


def append_jsonl(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()


def base_record(template_id, seed, compile_seconds, overrides):
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "template_id": template_id,
        "seed": seed,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "overrides": safe_json(overrides),
        "compile_seconds": round(compile_seconds, 6),
        "max_generation_iterations": MAX_GENERATION_ITERATIONS,
        "max_simulation_steps": MAX_SIMULATION_STEPS,
        "status": None,
        "error_type": None,
        "error": None,
        "traceback": None,
        "generation_iterations": None,
        "generation_seconds": None,
        "simulation_seconds": None,
        "simulated_seconds": None,
        "total_run_seconds": None,
        "params": None,
        "objects": None,
        "states": None,
        "termination_type": None,
        "termination_reason": None,
    }


def finish_record(record, output, run_start):
    record["total_run_seconds"] = round(time.time() - run_start, 6)
    append_jsonl(output, record)


def run_seed(scenario, simulator, template_id, seed, compile_seconds,
             overrides, output):
    record = base_record(
        template_id,
        seed,
        compile_seconds,
        overrides,
    )

    run_start = time.time()

    seed_everything(seed)

    # Rebuild the external sampler after seeding.
    scenario.resetExternalSampler()

    # Generate.
    t0 = time.time()

    try:
        scene, iterations = scenario.generate(
            maxIterations=MAX_GENERATION_ITERATIONS
        )

    except RejectionException as exc:
        record["status"] = "generation_rejected"
        record["generation_seconds"] = round(time.time() - t0, 6)
        record["error_type"] = type(exc).__name__
        record["error"] = str(exc)

        finish_record(record, output, run_start)
        return record

    except Exception as exc:
        record["status"] = "generation_error"
        record["generation_seconds"] = round(time.time() - t0, 6)
        record["error_type"] = type(exc).__name__
        record["error"] = str(exc)
        record["traceback"] = traceback.format_exc()

        finish_record(record, output, run_start)
        return record

    record["generation_iterations"] = iterations
    record["generation_seconds"] = round(time.time() - t0, 6)

    record["params"] = {
        str(k): safe_json(v)
        for k, v in scene.params.items()
    }

    record["objects"] = scene_objects(scene)

    # Simulate.
    t0 = time.time()

    try:
        simulation = simulator.simulate(
            scene,
            maxSteps=MAX_SIMULATION_STEPS,
            maxIterations=1,
        )

    except SimulationCreationError as exc:
        record["status"] = "spawn_failed"
        record["simulation_seconds"] = round(time.time() - t0, 6)
        record["error_type"] = type(exc).__name__
        record["error"] = str(exc)

        finish_record(record, output, run_start)
        return record

    except Exception as exc:
        record["status"] = "error"
        record["simulation_seconds"] = round(time.time() - t0, 6)
        record["error_type"] = type(exc).__name__
        record["error"] = str(exc)
        record["traceback"] = traceback.format_exc()

        finish_record(record, output, run_start)
        raise WorkerMustStop()

    record["simulation_seconds"] = round(time.time() - t0, 6)

    if simulation is None:
        record["status"] = "simulation_rejected"

        finish_record(record, output, run_start)
        return record

    result = simulation.result
    states = len(result.trajectory)

    record["status"] = "completed"
    record["states"] = states
    record["termination_type"] = str(result.terminationType)
    record["termination_reason"] = safe_json(
        result.terminationReason
    )

    timestep = float(scene.params.get("timestep", 0.1))
    record["simulated_seconds"] = round(
        max(0, states - 1) * timestep,
        3,
    )

    finish_record(record, output, run_start)
    return record


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("template_id", type=int)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-count", type=int, default=1)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--param",
        action="append",
        metavar="NAME=VALUE",
    )

    args = parser.parse_args()

    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit(
            "Set PYTHONHASHSEED=0 before starting Python."
        )

    if args.seed_count < 1:
        raise SystemExit("--seed-count must be at least 1")

    path = DATA_DIR / "{}.scenic".format(args.template_id)

    if not path.is_file():
        raise SystemExit(
            "Template not found: {}".format(path)
        )

    overrides = parse_params(args.param)

    sampler = overrides.get("verifaiSamplerType")
    if sampler is not None and sampler != "random":
        raise SystemExit("Baseline requires verifaiSamplerType=random")

    overrides["verifaiSamplerType"] = "random"

    print("=" * 78)
    print("PHASE 3 - TASK 1 WORKER")
    print("=" * 78)
    print("template: ", args.template_id)
    print(
        "seeds:    {}..{}".format(
            args.seed_start,
            args.seed_start + args.seed_count - 1,
        )
    )
    print("output:   ", args.output)
    print("overrides:", overrides or "none")

    # Compile once.
    seed_everything(args.seed_start)

    t0 = time.time()

    scenario = scenic.scenarioFromFile(
        str(path),
        params=overrides,
    )

    compile_seconds = time.time() - t0

    print(
        "\nCompiled once in {:.2f} s".format(
            compile_seconds
        )
    )

    simulator = None

    try:
        simulator = scenario.getSimulator()

        for seed in range(
            args.seed_start,
            args.seed_start + args.seed_count,
        ):
            print(
                "\nseed {} ...".format(seed),
                end=" ",
                flush=True,
            )

            record = run_seed(
                scenario=scenario,
                simulator=simulator,
                template_id=args.template_id,
                seed=seed,
                compile_seconds=compile_seconds,
                overrides=overrides,
                output=args.output,
            )

            print(record["status"])

    except WorkerMustStop:
        print(
            "\nStopping after a simulation error; "
            "CARLA should be restarted."
        )
        sys.exit(3)

    finally:
        if simulator is not None:
            simulator.destroy()

    print("\nWritten:", args.output)


if __name__ == "__main__":
    main()
