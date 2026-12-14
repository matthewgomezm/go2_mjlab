"""Time a policy ONNX on ONNX Runtime CPU, the way the Go2 deploy code runs it.

Default session options match unitree_rl_mjlab's algorithms.h. Use --threads to
cap intra-op threads as a rough stand-in for the Jetson's ARM cores. Pure python
+ numpy + onnxruntime, so it can be copied to the robot as-is.

  python bench_onnx.py onnx/a.onnx onnx/b.onnx --threads 4
"""

import argparse
import time

import numpy as np
import onnxruntime as ort

_DTYPES = {"tensor(float)": np.float32, "tensor(int64)": np.int64}


def bench(path: str, threads: int, warmup: int, runs: int) -> tuple[float, float]:
  opts = ort.SessionOptions()
  if threads > 0:
    opts.intra_op_num_threads = threads
  sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
  rng = np.random.default_rng(0)
  feeds = {
    i.name: rng.random(
      [d if isinstance(d, int) else 1 for d in i.shape], dtype=np.float32
    ).astype(_DTYPES[i.type])
    for i in sess.get_inputs()
  }
  for _ in range(warmup):
    sess.run(None, feeds)
  times = np.empty(runs)
  for k in range(runs):
    t0 = time.perf_counter()
    sess.run(None, feeds)
    times[k] = time.perf_counter() - t0
  return 1e3 * times.mean(), 1e3 * np.percentile(times, 99)


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("onnx", nargs="+")
  p.add_argument("--threads", type=int, default=0, help="0 = ORT default")
  p.add_argument("--warmup", type=int, default=50)
  p.add_argument("--runs", type=int, default=1000)
  a = p.parse_args()
  print(f"threads={a.threads or 'default'}  runs={a.runs}")
  for path in a.onnx:
    mean, p99 = bench(path, a.threads, a.warmup, a.runs)
    print(f"{mean:8.3f} ms mean  {p99:8.3f} ms p99  {path}")


if __name__ == "__main__":
  main()
