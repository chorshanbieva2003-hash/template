"""
Phase 3 - Step 1: run one Scenic template in CARLA.

"""

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import scenic


DATA_DIR = Path(r"C:\Users\chors\Desktop\template\scenarios\data")

DEFAULT_SEED = 0
MAX_GENERATION_ITERATIONS = 2000
MAX_SIMULATION_STEPS = 1000
CLOSE_DISTANCE = 1.0          # m; object pairs closer than this are flagged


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

        try:
            value = float(value)
        except ValueError:
            value = value.strip()

        params[name] = value

    return params


def print_scene(scene):
    print("\nSCENE")
    print("  objects:", len(scene.objects))

    for i, obj in enumerate(scene.objects):
        role = "ego" if obj is scene.egoObject else "actor"

        print(
            "  {:>2} {:<5} {:<18} position={} heading={} speed={}".format(
                i,
                role,
                                "{} [{}]".format(type(obj).__name__, getattr(obj, "blueprint", "?")),
                getattr(obj, "position", None),
                getattr(obj, "heading", None),
                getattr(obj, "speed", None),
            )
        )

    # Pairs of objects placed very close to each other (possible spawn overlap)
    objs = list(scene.objects)
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            a, b = objs[i].position, objs[j].position
            d = math.hypot(a[0] - b[0], a[1] - b[1])
            if d < CLOSE_DISTANCE:
                print("  WARNING objects {} and {} are only {:.2f} m apart".format(i, j, d))

    print("\nGLOBAL PARAMETERS")

    for name in sorted(scene.params):
        print("  {} = {}".format(name, scene.params[name]))


def remove_leftover_actors(params):
    """Destroy every vehicle, pedestrian, walker controller and sensor in the
    CARLA world. Used after a failed run, because Scenic 2.1 does not clean
    up objects it spawned before a SimulationCreationError."""
    try:
        import carla
        client = carla.Client(str(params.get("address", "127.0.0.1")), int(params.get("port", 2000)))
        client.set_timeout(float(params.get("timeout", 10)))
        world = client.get_world()
        actors = [a for a in world.get_actors()
                  if a.type_id.startswith(("vehicle.", "walker.", "controller.ai.walker", "sensor."))]
        for a in actors:
            if a.type_id.startswith("sensor.") and hasattr(a, "stop"):
                try:
                    a.stop()
                except Exception:
                    pass
        client.apply_batch_sync([carla.command.DestroyActor(a) for a in actors], False)
        print("  cleanup: removed {} leftover actor(s)".format(len(actors)))
    except Exception as exc:
        print("  cleanup FAILED: {}: {}".format(type(exc).__name__, exc))


def run(template_id, seed, overrides):
    path = DATA_DIR / "{}.scenic".format(template_id)

    if not path.is_file():
        raise SystemExit("Template not found: {}".format(path))

    print("=" * 78)
    print("PHASE 3 - STEP 1")
    print("=" * 78)
    print("template: ", template_id)
    print("file:     ", path)
    print("seed:     ", seed)
    print("overrides:", overrides or "none")

    seed_everything(seed)

    # Compile
    t0 = time.time()
    scenario = scenic.scenarioFromFile(
        str(path),
        params=overrides,
    )
    print("\nCompiled in {:.2f} s".format(time.time() - t0))

    # Generate one valid scene
    t0 = time.time()

    try:
        scene, iterations = scenario.generate(
            maxIterations=MAX_GENERATION_ITERATIONS
        )
    except Exception as exc:
        if type(exc).__name__ == "RejectionException":
            print("\nRESULT")
            print("  status: generation rejected")
            print("  time:   {:.2f} s".format(time.time() - t0))
            return
        raise

    print(
        "Scene generated in {:.2f} s after {} iteration(s)".format(
            time.time() - t0,
            iterations,
        )
    )

    print_scene(scene)

    # Run in CARLA
    simulator = None
    failed = False

    try:
        print("\nConnecting to CARLA...")
        simulator = scenario.getSimulator()

        print("Running simulation...")
        t0 = time.time()

        try:
            simulation = simulator.simulate(
                scene,
                maxSteps=MAX_SIMULATION_STEPS,
                maxIterations=1,
            )
        except Exception as exc:
            failed = True
            if type(exc).__name__ == "SimulationCreationError":
                print("\nRESULT")
                print("  status:   spawn failed")
                print("  error:    {}".format(exc))
                print("  run time: {:.2f} s".format(time.time() - t0))
                return
            raise

        elapsed = time.time() - t0

        if simulation is None:
            failed = True
            print("\nRESULT")
            print("  status: simulation rejected")
            print("  run time: {:.2f} s".format(elapsed))
            return

        result = simulation.result

        print("\nRESULT")
        print("  status:      completed")
        print("  run time:    {:.2f} s".format(elapsed))
        print("  states:      {}".format(len(result.trajectory)))
        print("  termination: {}".format(result.terminationType))
        print("  reason:      {}".format(result.terminationReason))

    except Exception:
        failed = True
        raise

    finally:
        if simulator is not None:
            simulator.destroy()
        if failed:
            remove_leftover_actors(scene.params)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("template_id", type=int)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--param",
        action="append",
        metavar="NAME=VALUE",
    )

    args = parser.parse_args()

    run(
        args.template_id,
        args.seed,
        parse_params(args.param),
    )


if __name__ == "__main__":
    main()