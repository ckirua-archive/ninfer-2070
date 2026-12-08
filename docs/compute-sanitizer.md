# compute-sanitizer notes

Optional CUDA memory / race checks when reviving benches on Turing.

## Setup

```bash
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
```

Requires `compute-sanitizer` from the CUDA toolkit (same root as `nvcc`).

## Example

```bash
compute-sanitizer --tool memcheck ./build/ninfer_bench --quick
```

Keep runs short (`--quick`); full shapes are heavy on an 8 GiB card.
