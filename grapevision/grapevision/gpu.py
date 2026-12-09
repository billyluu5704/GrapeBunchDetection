"""Chooses the least-loaded GPU from nvidia-smi and pins this process to it.

`use_best_gpu()` sets CUDA_VISIBLE_DEVICES to the chosen GPU's UUID. From
then on the GPU is always device 0 ("0" or "cuda:0"), and the index-order
mismatch between nvidia-smi and CUDA cannot select the wrong card. Call it
before the first CUDA call in the process. Uses only the standard library.

GPUs with less than `min_total_mb` memory (display adapters) or less than
`min_free_mb` free are skipped. The rest are ranked by average utilization
(lowest first, rounded to 10%), then by free memory (most first). The choice
is a snapshot: another job can still start on the same GPU afterwards.

Typical usage:

    device = use_best_gpu()  # "0"
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Any

QUERY = "index,uuid,name,memory.total,memory.used,utilization.gpu"

# One GPU as read from nvidia-smi: index, uuid, name, total (MiB),
# free (MiB) and util (%).
GpuInfo = dict[str, Any]


def read_gpus() -> list[GpuInfo]:
    """Reads every GPU's memory and utilization from nvidia-smi once.

    Returns:
        One dict per GPU with keys index, uuid, name, total, free and util.

    Raises:
        subprocess.CalledProcessError: If nvidia-smi fails.
    """
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    gpus = []
    for line in out.strip().splitlines():
        index, uuid, name, total, used, util = (
            f.strip() for f in line.split(",")
        )
        gpus.append(
            {
                "index": int(index),
                "uuid": uuid,
                "name": name,
                "total": int(total),
                "free": int(total) - int(used),
                "util": float(util),
            }
        )
    return gpus


def sample(samples: int, interval: float) -> list[GpuInfo]:
    """Reads the GPUs several times and averages utilization.

    A single utilization reading is noisy, so it is averaged.

    Args:
        samples: Number of readings.
        interval: Seconds between readings.

    Returns:
        The last reading, with `util` replaced by the average.
    """
    runs = []
    for i in range(samples):
        if i:
            time.sleep(interval)
        runs.append(read_gpus())
    gpus = runs[-1]
    for g in gpus:
        g["util"] = sum(
            r_g["util"] for r in runs for r_g in r if r_g["index"] == g["index"]
        ) / len(runs)
    return gpus


def choose(
    gpus: list[GpuInfo], min_free_mb: int, min_total_mb: int
) -> GpuInfo | None:
    """Picks the best GPU from a reading.

    Args:
        gpus: Output of `read_gpus` or `sample`.
        min_free_mb: Skip GPUs with less free memory than this.
        min_total_mb: Skip GPUs with less total memory than this.

    Returns:
        The GPU with the lowest utilization (rounded to 10%), then the most
        free memory; None if no GPU qualifies.
    """
    ok = [
        g
        for g in gpus
        if g["total"] >= min_total_mb and g["free"] >= min_free_mb
    ]
    return min(
        ok, key=lambda g: (round(g["util"] / 10), -g["free"]), default=None
    )


def select_gpu(
    min_free_mb: int = 10000,
    min_total_mb: int = 16000,
    samples: int = 3,
    interval: float = 1.0,
    verbose: bool = True,
) -> GpuInfo:
    """Samples the GPUs and chooses the best one.

    Args:
        min_free_mb: Skip GPUs with less free memory than this.
        min_total_mb: Skip GPUs with less total memory than this, such as
            display adapters.
        samples: Utilization readings to average.
        interval: Seconds between readings.
        verbose: Print every GPU and the choice to stderr.

    Returns:
        The chosen GPU.

    Raises:
        RuntimeError: If no GPU has enough free memory.
    """
    gpus = sample(samples, interval)
    if verbose:
        for g in gpus:
            print(
                f"  GPU {g['index']}: {g['name']}  free {g['free']} MiB  "
                f"util {g['util']:.0f}%",
                file=sys.stderr,
            )
    best = choose(gpus, min_free_mb, min_total_mb)
    if best is None:
        raise RuntimeError(
            f"no GPU with {min_free_mb} MiB free; lower min_free_mb or wait"
        )
    if verbose:
        print(f"chosen: GPU {best['index']} ({best['uuid']})", file=sys.stderr)
    return best


def use_best_gpu(**kwargs: Any) -> str:
    """Pins this process to the best GPU.

    Args:
        **kwargs: Passed to `select_gpu`.

    Returns:
        The GPU's device id inside this process, always "0".
    """
    best = select_gpu(**kwargs)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = best["uuid"]
    return "0"
