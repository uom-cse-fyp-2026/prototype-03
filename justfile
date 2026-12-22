set shell := ["bash", "-eu", "-o", "pipefail", "-c"]
set positional-arguments

default:
    @just --list

# Inspect the host and project tools.
doctor:
    @bash ./nm doctor

# Set up Python, CMake, Ninja, and LLVM/MLIR in the project directory.
setup:
    @/usr/bin/python3 tools/jobs.py start setup

# Build the shared model runner in tmux; repeat --model to prefetch checkpoints.
build *args:
    @source ./env.sh && "$NM_PYTHON" tools/jobs.py start llm-build "$@"

# Launch the full experiment for exactly one model in tmux.
run *args:
    @source ./env.sh && "$NM_PYTHON" tools/jobs.py start llm-run "$@"

# Bootstrap, build and test both backends, then run paired quick and full experiments.
ap-all *args:
    @/usr/bin/python3 tools/jobs.py start --detach ap-suite all "$@"

# Continue a paired quick and full run without reinstalling or rebuilding the frozen runner.
ap-resume *args:
    @/usr/bin/python3 tools/jobs.py start --detach ap-suite resume "$@"

# Set up the VM, build the runner and run offline checks without downloading a model.
ap-setup:
    @/usr/bin/python3 tools/jobs.py start --detach ap-suite setup

# Run AnyPrecision checkpoint checks, calibration and the quick benchmark.
ap-quick *args:
    @/usr/bin/python3 tools/jobs.py start --detach ap-suite quick "$@"

# Run the full AnyPrecision experiment, including full-profile checkpoint checks.
ap-full *args:
    @/usr/bin/python3 tools/jobs.py start --detach ap-suite full "$@"

# Compare AnyPrecision and GGML on matched CPUs. Add --profile full for the full run.
ap-compare *args:
    @/usr/bin/python3 tools/jobs.py start --detach ap-suite compare "$@"

# Print the estimated workload for one AnyPrecision profile.
ap-plan *args:
    @bash ./nm llm-multi plan --weight-backend anyprec "$@"

# Run one AnyPrecision stage in tmux, e.g. just ap force --precision w5-a8.
ap command *args:
    @source ./env.sh && "$NM_PYTHON" tools/jobs.py start --detach llm-multi "$1" --weight-backend anyprec "${@:2}"

# Generate with one selected model and its frozen adaptive policy.
generate *args:
    @bash ./nm llm-generate "$@"

# Capture independent BF16 PyTorch projection references for one decode token.
reference *args:
    @bash ./nm llm-reference "$@"

# Run job-control and model-selection regression tests.
test:
    @/usr/bin/python3 tests/test_jobs.py
    @source ./env.sh && "$NM_PYTHON" tests/test_llm_workflow.py

# Check native kernels and both decoder graphs using tiny generated fixtures.
test-llm directory="build/llm":
    @source ./env.sh && "$NM_PYTHON" tests/test_llm_native.py "$1"

status:
    @/usr/bin/python3 tools/jobs.py status

logs:
    @/usr/bin/python3 tools/jobs.py logs

attach:
    @/usr/bin/python3 tools/jobs.py attach

stop:
    @/usr/bin/python3 tools/jobs.py stop

jobs:
    @/usr/bin/python3 tools/jobs.py list

# Update only while the VM is idle.
pull:
    @/usr/bin/python3 tools/jobs.py guard
    git pull --ff-only
