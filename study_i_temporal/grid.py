"""Two-second timing, duration unions and executable upstream alignment audit."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

STEP = 2
STOP = 260
N_TRS = STOP // STEP
BLOCK_TRS = 13
BLOCK = STEP * BLOCK_TRS
TRAIL = 10
LONG = 30
GRID = np.arange(0, STOP, STEP)


def event_bins(offsets: list[float] | np.ndarray) -> np.ndarray:
    """Assign offsets on (0, 260], returning -1 for invalid or out-of-range values."""
    data = np.asarray(offsets, dtype=float)
    eligible = np.isfinite(data) & (data > 0) & (data <= STOP)
    return np.where(eligible, np.searchsorted(GRID, data, side="left") - 1, -1)


def event_bin(offset: float | None) -> int:
    """Locate a single ending event, with -1 reserved for missing assignments."""
    return int(event_bins([offset])[0])


def overlap(start: float, end: float, lo: float, hi: float) -> float:
    """Return duration in the intersection of two spans."""
    return max(0.0, min(end, hi) - max(start, lo))


def union_duration(spans: list[tuple[float, float]], lo: float, hi: float) -> float:
    """Clip spans to the requested interval and measure their union."""
    ordered = sorted((max(lo, start), min(hi, end)) for start, end in spans if overlap(start, end, lo, hi))
    right, total = lo, 0.0
    for start, end in ordered:
        total += max(0.0, end - max(start, right))
        right = max(right, end)
    return total


def span_blocks(start: float, end: float) -> tuple[int, ...]:
    """Find blocks with strictly positive source-span overlap."""
    return tuple(i for i, lo in enumerate(range(0, STOP, BLOCK)) if overlap(start, end, lo, lo + BLOCK))


def upstream_alignment(path: Path) -> tuple[object, object]:
    """Extract only the upstream alignment function bodies, avoiding data/model loading."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    names = {"preproc_align", "preproc_align_split"}
    methods = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != names:
        raise ValueError("Both original alignment functions must be available")
    return tuple(compile(ast.Module(body=[node], type_ignores=[]), path.as_posix(), "exec")
                 for node in sorted(methods, key=lambda node: node.name))


def alignment_audit(path: Path, offsets: list[float]) -> dict:
    """Run the actual upstream bodies with synthetic embeddings and check boundary semantics."""
    full, split = upstream_alignment(path)
    edges = [0.001, 2, 4, 24, 26, 28, 52, 258, 260]
    synthetic = sorted(set(edges + [float(np.nextafter(x, direction)) for x in range(2, 260, 2)
                                   for direction in (0, np.inf)]))

    def run(code: object, values: list[float], name: str, inputs: object) -> np.ndarray:
        namespace = {"np": np, "pd": SimpleNamespace(read_csv=lambda _: pd.DataFrame({"end": values})),
                     "embed_words": lambda embeddings, ids: ids.astype(int), "imputate_na": lambda x: x}
        exec(code, namespace)
        return namespace[name]("fixture", inputs)

    for values in (synthetic, offsets):
        actual = run(full, values, "preproc_align", None)
        np.testing.assert_array_equal(actual, event_bins(values))
    for bad in (0, -1):
        try:
            run(full, [bad], "preproc_align", None)
        except IndexError:
            continue
        raise AssertionError(f"Original preproc_align unexpectedly accepted {bad}")
    np.testing.assert_array_equal(run(full, [261, np.nan], "preproc_align", None), np.array([], dtype=int))
    probes = [0, 2, 4, 24, 26, 28, 52, 258, 260]
    layers = [np.array([[v] for v in probes if lo < v < lo + BLOCK], dtype=float).reshape(-1, 1)
              for lo in range(0, STOP, BLOCK)]
    actual = run(split, probes, "preproc_align_split", layers)
    split_results = {float(value): i for i, (value,) in enumerate(actual) if np.isfinite(value)}
    for value in probes:
        expected = value // STEP if value % BLOCK else None
        if split_results.get(value) != expected:
            raise AssertionError("Unexpected upstream split-context boundary semantics")
    return {"source_offsets_verified": len(offsets), "synthetic_valid_offsets_verified": len(synthetic),
            "full_boundary_examples": dict(zip(probes, event_bins(probes).tolist(), strict=True)),
            "split_boundary_examples": {value: split_results.get(value) for value in probes},
            "upstream_full": "strictly earlier grid point for ending events; excludes endings >260 and missing",
            "upstream_split": "strict interior of each 26s block; side=right, truncates mismatched embedding/row arrays, clips indices and mean-imputes within chunk",
            "source_events_at_internal_block_end": sum(v % BLOCK == 0 and v < STOP for v in offsets),
            "source_events_at_scan_end": sum(v == STOP for v in offsets),
            "source_events_at_other_exact_grid_edges": sum(v % STEP == 0 and v % BLOCK != 0 for v in offsets),
            "additional_shift_tr": 0}
