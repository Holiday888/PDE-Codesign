"""Read 257-point airfoils in contour order and preserve their original scales."""

from contextlib import ExitStack
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch


POINTS = 257


def read_contour(path):
    """Return [x0, ..., x256, y0, ..., y256] and the inverse affine transform."""
    xy = np.loadtxt(path, dtype=np.float64)
    if xy.shape != (POINTS, 2) or not np.isfinite(xy).all():
        raise ValueError(f"{path} must contain exactly {POINTS} finite x, y pairs.")
    origin = xy.min(axis=0)
    span = np.ptp(xy, axis=0)
    if not np.isfinite(span).all() or (span <= 0).any():
        raise ValueError(f"Both axes need a positive finite range in {path}.")
    normalized = 2 * (xy - origin) / span - 1
    return normalized.T.flatten().astype(np.float32), origin, span


def restore_contour(vector, origin, span):
    """Reconstruct coordinates in the source file's frame, with no extra scaling."""
    xy = np.asarray(vector, dtype=np.float64).reshape(2, POINTS).T
    return (xy + 1) * 0.5 * span + origin


def prepare(folder, output, *, seed=42, limit=None, workers=1):
    """Shuffle contours with a fixed seed and cache the training and validation split."""
    output = Path(output)
    if output.suffix != ".npz":
        raise ValueError("Use a .npz file for the prepared dataset.")
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("Use at least one worker.")
    paths = sorted(Path(folder).glob("*.dat"))
    if limit is not None:
        if not 2 <= limit <= len(paths):
            raise ValueError("Choose a limit between two and the number of input files.")
        paths = paths[:limit]
    size = len(paths)
    if size < 2:
        raise ValueError("At least two .dat files are required.")
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    ntrain = size - max(1, size // 1000)
    shapes = np.empty((size, 2 * POINTS), dtype=np.float32)
    origins = np.empty((size, 2), dtype=np.float64)
    spans = np.empty_like(origins)
    ordered = [paths[j] for j in order]
    # Ordered mapping preserves the split and row identities across worker counts.
    with ExitStack() as stack:
        if workers == 1:
            rows = map(read_contour, ordered)
        else:
            pool = stack.enter_context(Pool(workers))
            rows = pool.imap(read_contour, ordered, chunksize=64)
        for i, row in enumerate(rows):
            shapes[i], origins[i], spans[i] = row
            if (i + 1) % 10000 == 0:
                print(f"Read {i + 1}/{size} contours", flush=True)
    names = np.array([path.name for path in ordered])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez(stream, shapes=shapes, origins=origins, spans=spans, names=names,
                 ntrain=ntrain, seed=seed)
    return ntrain, size - ntrain


def load_split(path):
    """The final rows of the prepared array are reserved for validation."""
    with np.load(path, allow_pickle=False) as data:
        x = data["shapes"]
        n = int(data["ntrain"])
    if x.ndim != 2 or x.shape[1] != 2 * POINTS or not 0 < n < len(x):
        raise ValueError("Invalid contour matrix or split.")
    if x.dtype != np.float32 or not np.isfinite(x).all() or x.min() < -1 or x.max() > 1:
        raise ValueError("Expected finite float32 contours normalized to [-1, 1].")
    return torch.from_numpy(x[:n]), torch.from_numpy(x[n:])
