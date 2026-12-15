"""
Phase 3 - Task 2 worker: runs, logs and raw signals.

"""

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
import sys
import time
import traceback
import types
import weakref
from datetime import datetime, timezone
from pathlib import Path

import carla
import numpy as np
import scenic

from scenic.core.distributions import RejectionException
from scenic.core.simulators import SimulationCreationError
from scenic.simulators.carla.simulator import CarlaSimulation


DATA_DIR = Path(r"C:\Users\chors\Desktop\template\scenarios\data")

DEFAULT_OUTPUT = Path("runs.jsonl")
DEFAULT_RAW_DIR = Path("raw_signals")

MAX_GENERATION_ITERATIONS = 2000
MAX_SIMULATION_STEPS = 1000


class WorkerMustStop(Exception):
    """Raised after logging an error that may have left CARLA in a bad state."""


class SensorSetupError(Exception):
    """The ego collision sensor could not be created (infrastructure error,
    not an invalid scene)."""


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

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


def vector_value(value):
    if value is None:
        return None

    try:
        return [float(v) for v in value]
    except (TypeError, ValueError):
        return str(value)


def scene_objects(scene):
    objects = []

    for i, obj in enumerate(scene.objects):
        objects.append({
            "index": i,
            "role": "ego" if obj is scene.egoObject else "actor",
            "class": type(obj).__name__,
            "blueprint": safe_json(getattr(obj, "blueprint", None)),
            "position": vector_value(getattr(obj, "position", None)),
            "heading": safe_json(getattr(obj, "heading", None)),
            "speed": safe_json(getattr(obj, "speed", None)),
        })

    return objects


# ---------------------------------------------------------------------
# Recording simulation
# ---------------------------------------------------------------------

class RecordingCarlaSimulation(CarlaSimulation):
    """Scenic's CARLA simulation plus an ego collision sensor and full
    per-step states in the trajectory."""

    def __init__(self, *args, **kwargs):
        # Must exist before Scenic's constructor spawns the objects.
        self.collisions = []
        self.collision_sensor = None
        self._spawned_actors = []      # every CARLA actor spawned for this run

        try:
            super().__init__(*args, **kwargs)
        except SensorSetupError:
            # Scenic does not clean up after our own error: remove the
            # sensor and every actor spawned so far, then report it.
            self._destroy_spawned_actors()
            raise

    # -- sensor ----------------------------------------------------------

    def createObjectInSimulator(self, obj):
        actor = super().createObjectInSimulator(obj)
        if actor is not None:
            self._spawned_actors.append(actor)

        # Attach the sensor right after the ego exists, before the other
        # objects are spawned and before the initial world ticks.
        if obj is self.scene.egoObject and self.collision_sensor is None:
            self._attach_collision_sensor(actor)

        return actor

    def _attach_collision_sensor(self, ego_actor):
        try:
            blueprint = self.blueprintLib.find("sensor.other.collision")
            self.collision_sensor = self.world.spawn_actor(
                blueprint,
                carla.Transform(),
                attach_to=ego_actor,
            )

            weak_self = weakref.ref(self)
            self.collision_sensor.listen(
                lambda event: RecordingCarlaSimulation._on_collision(weak_self, event)
            )

        except Exception as exc:
            raise SensorSetupError(
                "Unable to create ego collision sensor: {}".format(exc)
            ) from exc

    @staticmethod
    def _on_collision(weak_self, event):
        simulation = weak_self()

        if simulation is None:
            return

        impulse = event.normal_impulse
        other = event.other_actor

        simulation.collisions.append({
            "carla_frame": int(event.frame),
            "other_actor_id": getattr(other, "id", None),
            "other_actor_type": getattr(other, "type_id", None),
            "impulse": [
                float(impulse.x),
                float(impulse.y),
                float(impulse.z),
            ],
            "impulse_magnitude": math.sqrt(
                impulse.x ** 2
                + impulse.y ** 2
                + impulse.z ** 2
            ),
        })

    def _stop_sensor(self):
        sensor = getattr(self, "collision_sensor", None)

        if sensor is not None:
            try:
                sensor.stop()
            except Exception:
                pass

            try:
                sensor.destroy()
            except Exception:
                pass

            self.collision_sensor = None

    def _destroy_spawned_actors(self):
        """Remove the sensor and every actor this run spawned. Uses our own
        list, so it does not depend on when Scenic sets obj.carlaActor."""
        self._stop_sensor()

        for actor in getattr(self, "_spawned_actors", []):
            controller = getattr(actor, "controller", None)
            if controller is not None:
                try:
                    controller.stop()
                    controller.destroy()
                except Exception:
                    pass

            try:
                actor.destroy()
            except Exception:
                pass

    # -- per-step state ----------------------------------------------------

    def currentState(self):
        snapshot = self.world.get_snapshot()

        state = {
            "step": int(self.currentTime),
            "sim_time": round(self.currentTime * self.timestep, 6),
            "carla_frame": int(snapshot.frame),
            "objects": [],
        }

        for i, obj in enumerate(self.objects):
            actor = getattr(obj, "carlaActor", None)

            state["objects"].append({
                "index": i,
                "role": "ego" if obj is self.scene.egoObject else "actor",
                "class": type(obj).__name__,
                "blueprint": safe_json(getattr(obj, "blueprint", None)),
                "carla_actor_id": getattr(actor, "id", None),
                "position": vector_value(getattr(obj, "position", None)),
                "heading": safe_json(getattr(obj, "heading", None)),
                "velocity": vector_value(getattr(obj, "velocity", None)),
                "speed": safe_json(getattr(obj, "speed", None)),
            })

        return state

    def destroy(self):
        self._stop_sensor()
        super().destroy()


def install_recording_simulation(simulator):
    """Make the Scenic CARLA simulator create RecordingCarlaSimulation."""

    def create_simulation(this, scene, verbosity=0):
        this.scenario_number += 1

        return RecordingCarlaSimulation(
            scene,
            this.client,
            this.tm,
            this.timestep,
            render=this.render,
            record=this.record,
            scenario_number=this.scenario_number,
            verbosity=verbosity,
        )

    simulator.createSimulation = types.MethodType(
        create_simulation,
        simulator,
    )


# ---------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------

def append_jsonl(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")

    with temp.open("w", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True)
        f.write("\n")
        f.flush()

    temp.replace(path)


def raw_file_path(raw_dir, template_id, seed):
    return raw_dir / "template_{:03d}_seed_{:06d}.json".format(
        template_id,
        seed,
    )


def write_raw_signals(path, template_id, seed, simulation):
    result = simulation.result

    frame_to_step = {}
    for state in result.trajectory:
        if isinstance(state, dict):
            frame_to_step[state["carla_frame"]] = state["step"]

    collisions = []
    for collision in simulation.collisions:
        row = dict(collision)
        # None = before the first recorded state (during scene setup)
        row["step"] = frame_to_step.get(row["carla_frame"])
        collisions.append(row)

    data = {
        "template_id": template_id,
        "seed": seed,
        "timestep": float(simulation.timestep),
        "states": len(result.trajectory),
        "termination_type": str(result.terminationType),
        "termination_reason": str(result.terminationReason),
        "collision_count": len(collisions),
        "collisions": collisions,
        "trajectory": safe_json(result.trajectory),
    }

    write_json(path, data)
    return len(collisions)


def rejection_reason(text):
    """Scenic's rejection message(s) from the captured output, or the last
    lines of the output if no explicit message was printed."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    reasons = [l for l in lines if "because of" in l or "Rejected" in l]
    if reasons:
        return " | ".join(reasons)
    return " | ".join(lines[-3:]) if lines else None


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
        "collision_count": None,
        "raw_signals_file": None,
        "rejection_reason": None,
    }


def finish_record(record, output, run_start):
    record["total_run_seconds"] = round(time.time() - run_start, 6)
    append_jsonl(output, record)


# ---------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------

def run_seed(scenario, simulator, template_id, seed, compile_seconds,
             overrides, output, raw_dir, generated=None):
    record = base_record(
        template_id,
        seed,
        compile_seconds,
        overrides,
    )

    run_start = time.time()

    seed_everything(seed)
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
    if generated:
        record["generated_params"] = safe_json(generated)
        bad = {}
        for k, v in generated.items():
            got = scene.params.get(k)
            try:
                ok = got is not None and abs(float(got) - float(v)) <= 1e-6 * max(1.0, abs(float(v)))
            except (TypeError, ValueError):
                ok = False
            if not ok:
                bad[k] = safe_json(got)
        record["generated_params_applied"] = not bad
        if bad:
            record["generated_params_mismatch"] = bad

    # Simulate.
    t0 = time.time()

    # verbosity=2 makes Scenic print the reason when it rejects a
    # simulation; the output is captured and kept for rejected runs.
    scenic_output = io.StringIO()

    try:
        with contextlib.redirect_stdout(scenic_output):
            simulation = simulator.simulate(
                scene,
                maxSteps=MAX_SIMULATION_STEPS,
                maxIterations=1,
                verbosity=2,
            )

    except SimulationCreationError as exc:
        record["status"] = "spawn_failed"
        record["simulation_seconds"] = round(time.time() - t0, 6)
        record["error_type"] = type(exc).__name__
        record["error"] = str(exc)

        finish_record(record, output, run_start)
        return record

    except Exception as exc:
        # Includes SensorSetupError: an infrastructure error, not an
        # invalid scene.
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
        record["rejection_reason"] = rejection_reason(scenic_output.getvalue())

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

    path = raw_file_path(raw_dir, template_id, seed)

    try:
        record["collision_count"] = write_raw_signals(
            path,
            template_id,
            seed,
            simulation,
        )
        record["raw_signals_file"] = str(path)

    except Exception as exc:
        record["status"] = "signal_write_error"
        record["error_type"] = type(exc).__name__
        record["error"] = str(exc)
        record["traceback"] = traceback.format_exc()

        finish_record(record, output, run_start)
        raise WorkerMustStop()

    finish_record(record, output, run_start)
    return record


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("template_id", type=int)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-count", type=int, default=1)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument(
        "--param",
        action="append",
        metavar="NAME=VALUE",
    )
    parser.add_argument(
        "--params-file",
        type=Path,
        default=None,
        help="JSONL with generated parameters per (template_id, seed)",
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
        raise SystemExit(
            "Baseline requires verifaiSamplerType=random"
        )

    overrides["verifaiSamplerType"] = "random"

    generated = {}
    params_sha = None
    if args.params_file is not None:
        raw = args.params_file.read_bytes()
        params_sha = hashlib.sha256(raw).hexdigest()
        for line in raw.decode("utf-8").splitlines():
            if line.strip():
                g = json.loads(line)
                if int(g["template_id"]) == args.template_id:
                    generated[int(g["seed"])] = {str(k): float(v) for k, v in g["params"].items()}
        missing = [sd for sd in range(args.seed_start, args.seed_start + args.seed_count) if sd not in generated]
        if missing:
            raise SystemExit("params file has no parameters for template {} seeds {}".format(args.template_id, missing))
        clash = set(k for p in generated.values() for k in p) & set(overrides)
        if clash:
            raise SystemExit("generated parameters clash with --param overrides: {}".format(sorted(clash)))

    args.raw_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("PHASE 3 - TASK 2 WORKER")
    print("=" * 78)
    print("template: ", args.template_id)
    print(
        "seeds:    {}..{}".format(
            args.seed_start,
            args.seed_start + args.seed_count - 1,
        )
    )
    print("output:   ", args.output)
    print("raw dir:  ", args.raw_dir)
    print("overrides:", overrides)
    if args.params_file is not None:
        print("params file:", args.params_file, "(sha256 {})".format(params_sha))

    def compile_scenario(extra):
        params = dict(overrides)
        params.update(extra)
        t_c = time.time()
        sc = scenic.scenarioFromFile(str(path), params=params)
        return sc, time.time() - t_c, params

    # Compile once (baseline) or once per seed (generated parameters).
    seed_everything(args.seed_start)

    first = generated.get(args.seed_start, {}) if generated else {}
    scenario, compile_seconds, run_overrides = compile_scenario(first)

    print(
        "\nCompiled {} in {:.2f} s".format(
            "for the first seed" if generated else "once",
            compile_seconds
        )
    )

    simulator = None

    try:
        simulator = scenario.getSimulator()
        install_recording_simulation(simulator)

        for seed in range(
            args.seed_start,
            args.seed_start + args.seed_count,
        ):
            print(
                "\nseed {} ...".format(seed),
                end=" ",
                flush=True,
            )

            if generated and seed != args.seed_start:
                seed_everything(seed)
                scenario, compile_seconds, run_overrides = compile_scenario(generated[seed])

            record = run_seed(
                scenario=scenario,
                simulator=simulator,
                template_id=args.template_id,
                seed=seed,
                compile_seconds=compile_seconds,
                overrides=dict(run_overrides, params_file_sha256=params_sha) if generated else overrides,
                output=args.output,
                raw_dir=args.raw_dir,
                generated=generated.get(seed) if generated else None,
            )

            extra = ""
            if record["status"] == "completed":
                extra = " (collisions: {})".format(record["collision_count"])
            if generated and record.get("generated_params_applied") is False:
                extra += " WARNING: generated parameters not applied"
            print(record["status"] + extra)

    except WorkerMustStop:
        print(
            "\nStopping after a worker error; "
            "CARLA should be restarted."
        )
        sys.exit(3)

    finally:
        if simulator is not None:
            try:
                simulator.destroy()
            except Exception as exc:
                print(
                    "simulator.destroy() failed: {}: {}".format(
                        type(exc).__name__,
                        exc,
                    )
                )

    print("\nWritten:", args.output)
    print("Raw signals:", args.raw_dir)


if __name__ == "__main__":
    main()