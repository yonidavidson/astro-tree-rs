"""Linux-only memory experiment. Each worker gets the same dense mapped cube."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np


def measure(folder, mode):
    from astro_tree_rs import build
    data = np.load(Path(folder)/"ramp.npy", mmap_mode="r")
    result = build(data, min_value=0, workers=4, block_pixels=262144,
                   scratch=folder if mode != "memory" else None,
                   tie_order="numpy" if mode == "memory" else mode)
    if len(result) != 1 or np.any(result.index_map != 0):
        raise ValueError("unexpected labeling of strictly increasing cube")
    print(hashlib.sha256(result.index_map).hexdigest())


def run():
    with TemporaryDirectory() as root:
        # Unique, contiguous, exactly representable float32 intensities.
        data = np.arange(1, 2**23+1, dtype="f4").reshape(128, 256, 256)
        if "--ties" in sys.argv:
            # Extended plateaus, still exactly one connected source.
            np.ceil(data/64, out=data)
        np.save(Path(root)/"ramp.npy", data)
        del data
        for mode in ["memory", "numpy", "mapped", "flat"]:
            with TemporaryDirectory(dir=root) as folder:
                (Path(folder)/"ramp.npy").symlink_to(Path(root)/"ramp.npy")
                with subprocess.Popen([sys.executable, __file__, folder, mode],
                                      stdout=subprocess.PIPE, text=True) as proc:
                    peaks = {"RssAnon": 0, "VmRSS": 0}
                    while proc.poll() is None:
                        try:
                            for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                                key = line.split(":")[0]
                                if key in peaks:
                                    peaks[key] = max(peaks[key], int(line.split()[1]))
                        except (FileNotFoundError, ProcessLookupError):
                            pass
                        time.sleep(.005)
                    if proc.returncode:
                        raise RuntimeError(mode)
                    print(json.dumps(dict(mode=mode, sampled_peak_KiB=peaks,
                                          labels=proc.stdout.read().strip())), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        run()
