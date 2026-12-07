"""Reproducible operating-speed and mesh-convergence study for Stage 3D.

Run from the repository root:
    python analysis/run_mode_sweep.py --output results/mode_sweep

The default hub radius is zero because no physical hub dimension has yet been
specified. Set --hub-radius to the measured/modelled value before treating the
results as representative of a particular rotor.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))

from mode_tracking import (  # noqa: E402
    coupled_modal_data,
    out_of_plane_modal_data,
    expand_coupled_modes,
    expand_out_of_plane_modes,
    interpolate_mode_shapes,
    modal_assurance_matrix,
    track_mode_sequence,
)
from rotating_beam_reference import make_coupled, make_oop  # noqa: E402


def assignment_margin_rows(modal_data_sequence, tracked):
    """Return best-vs-second-best MAC margins for each tracked transition."""
    n_modes = len(tracked["frequencies"][0])
    rows = []
    for step, (prev, current) in enumerate(
        zip(modal_data_sequence[:-1], modal_data_sequence[1:]), start=1
    ):
        _, prev_modes, mass = prev
        _, current_modes, _ = current
        matrix = modal_assurance_matrix(prev_modes, current_modes, weight=mass)
        sorted_rows = np.sort(matrix, axis=1)
        margins = sorted_rows[:, -1] - sorted_rows[:, -2]
        assignment = tracked["assignments"][step]
        selected = matrix[np.arange(n_modes), assignment]
        for mode in range(n_modes):
            rows.append({
                "step": step,
                "mode_track": mode + 1,
                "assigned_raw_mode": int(assignment[mode] + 1),
                "assigned_mac": float(selected[mode]),
                "best_vs_second_mac_margin": float(margins[mode]),
            })
    return rows


def minimum_relative_frequency_gap(frequencies):
    """Smallest pairwise gap divided by the lower frequency, over all steps."""
    frequencies = np.asarray(frequencies, dtype=float)
    best = (float("inf"), None, None, None)
    for step, row in enumerate(frequencies):
        for i in range(len(row)):
            for j in range(i + 1, len(row)):
                gap = abs(row[i] - row[j]) / min(row[i], row[j])
                if gap < best[0]:
                    best = (float(gap), step, i + 1, j + 1)
    return best


def run_speed_sweep(kind, speeds, n_elements, n_modes, hub_radius):
    if kind == "coupled":
        solver = lambda omega: coupled_modal_data(
            make_coupled(float(omega), n_elements, hub_radius=hub_radius), n_modes
        )
    elif kind == "out_of_plane":
        solver = lambda omega: out_of_plane_modal_data(
            make_oop(float(omega), n_elements, hub_radius=hub_radius), n_modes
        )
    else:
        raise ValueError(f"Unknown subsystem: {kind}")

    data = [solver(omega) for omega in speeds]
    tracked = track_mode_sequence(data)
    margins = assignment_margin_rows(data, tracked)
    margin_lookup = {(r["step"], r["mode_track"]): r for r in margins}

    rows = []
    for step, omega in enumerate(speeds):
        for mode in range(n_modes):
            diagnostic = margin_lookup.get((step, mode + 1), {})
            rows.append({
                "subsystem": kind,
                "omega_rad_s": float(omega),
                "mode_track": mode + 1,
                "frequency_rad_s": float(tracked["frequencies"][step, mode]),
                "transition_mac": float(tracked["mac_scores"][step, mode]),
                "assigned_raw_mode": (
                    int(tracked["assignments"][step][mode] + 1)
                ),
                "best_vs_second_mac_margin": diagnostic.get(
                    "best_vs_second_mac_margin", ""
                ),
            })

    min_gap = minimum_relative_frequency_gap(tracked["frequencies"])
    summary = {
        "subsystem": kind,
        "n_elements": n_elements,
        "n_modes": n_modes,
        "n_speed_points": len(speeds),
        "speed_min_rad_s": float(min(speeds)),
        "speed_max_rad_s": float(max(speeds)),
        "minimum_transition_mac": float(np.min(tracked["mac_scores"][1:])),
        "mean_transition_mac": float(np.mean(tracked["mac_scores"][1:])),
        "minimum_best_vs_second_mac_margin": float(
            min(r["best_vs_second_mac_margin"] for r in margins)
        ) if margins else None,
        "all_assignments_identity": all(
            np.array_equal(a, np.arange(n_modes))
            for a in tracked["assignments"][1:]
        ),
        "minimum_relative_frequency_gap": min_gap[0],
        "minimum_gap_at_omega_rad_s": float(speeds[min_gap[1]]),
        "minimum_gap_between_tracks": [min_gap[2], min_gap[3]],
    }
    return rows, summary


def displacement_shape_matrix(system_kind, system, modes, target):
    if system_kind == "coupled":
        full = expand_coupled_modes(system, modes)
        all_fields = interpolate_mode_shapes(
            np.linspace(0.0, system.L, system.n_nodes), full, target
        ).reshape(len(target), 3, modes.shape[1])
        # Compare physical displacement fields [u, v]; omit slope because it
        # has different units and should not be mixed into displacement MAC.
        return all_fields[:, :2, :].reshape(-1, modes.shape[1])
    full = expand_out_of_plane_modes(system, modes)
    all_fields = interpolate_mode_shapes(
        np.linspace(0.0, system.L, system.n_nodes), full, target
    ).reshape(len(target), 2, modes.shape[1])
    return all_fields[:, :1, :].reshape(-1, modes.shape[1])


def run_mesh_convergence(kind, speeds, meshes, n_modes, hub_radius):
    rows = []
    target = np.linspace(0.0, 1.0, 401)
    for omega in speeds:
        results = {}
        for ne in meshes:
            if kind == "coupled":
                system = make_coupled(float(omega), ne, hub_radius=hub_radius)
                freq, modes, _ = coupled_modal_data(system, n_modes)
            else:
                system = make_oop(float(omega), ne, hub_radius=hub_radius)
                freq, modes, _ = out_of_plane_modal_data(system, n_modes)
            shapes = displacement_shape_matrix(kind, system, modes, target)
            results[ne] = (freq, shapes)

        ref_freq, ref_shapes = results[max(meshes)]
        for ne in meshes:
            freq, shapes = results[ne]
            if ne == max(meshes):
                assignment = np.arange(n_modes)
                shape_scores = np.ones(n_modes)
            else:
                shape_mac = modal_assurance_matrix(ref_shapes, shapes)
                # Reference modes are rows; candidate mesh modes are columns.
                from scipy.optimize import linear_sum_assignment
                rr, cc = linear_sum_assignment(1.0 - shape_mac)
                assignment = np.full(n_modes, -1, dtype=int)
                assignment[rr] = cc
                shape_scores = shape_mac[np.arange(n_modes), assignment]
            for mode in range(n_modes):
                candidate = freq[assignment[mode]]
                rows.append({
                    "subsystem": kind,
                    "omega_rad_s": float(omega),
                    "n_elements": int(ne),
                    "reference_elements": int(max(meshes)),
                    "reference_mode": mode + 1,
                    "matched_candidate_mode": int(assignment[mode] + 1),
                    "relative_frequency_error_vs_reference": float(
                        abs(candidate - ref_freq[mode]) / ref_freq[mode]
                    ),
                    "displacement_shape_mac_vs_reference": float(shape_scores[mode]),
                })
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "mode_sweep")
    parser.add_argument("--hub-radius", type=float, default=0.0)
    parser.add_argument("--n-elements", type=int, default=16)
    parser.add_argument("--n-modes", type=int, default=8)
    parser.add_argument("--max-speed", type=float, default=500.0)
    parser.add_argument("--speed-step", type=float, default=10.0)
    parser.add_argument("--skip-mesh", action="store_true")
    args = parser.parse_args()

    if args.hub_radius < 0 or args.n_elements < 4 or args.n_modes < 2:
        parser.error("hub radius must be nonnegative; n-elements >= 4; n-modes >= 2")
    if args.speed_step <= 0 or args.max_speed < 0:
        parser.error("speed-step must be positive and max-speed nonnegative")

    args.output.mkdir(parents=True, exist_ok=True)
    speeds = np.arange(0.0, args.max_speed + 0.5 * args.speed_step, args.speed_step)
    summaries = []
    for kind in ("coupled", "out_of_plane"):
        rows, summary = run_speed_sweep(
            kind, speeds, args.n_elements, args.n_modes, args.hub_radius
        )
        write_csv(args.output / f"{kind}_speed_sweep.csv", rows)
        summaries.append(summary)

    mesh_rows = []
    if not args.skip_mesh:
        mesh_speeds = sorted(set([0.0, 100.0, 250.0, args.max_speed]))
        meshes = [8, 16, 32, 64]
        for kind in ("coupled", "out_of_plane"):
            mesh_rows.extend(run_mesh_convergence(
                kind, mesh_speeds, meshes, min(args.n_modes, 6), args.hub_radius
            ))
        write_csv(args.output / "mesh_convergence.csv", mesh_rows)

    metadata = {
        "model": "recovered report formulation implemented in reference/",
        "hub_radius_m": args.hub_radius,
        "note": (
            "hub_radius=0 is a mathematical baseline, not a measured hub geometry; "
            "same-formulation 64-element results are numerical comparators, not "
            "independent physical validation."
        ),
        "speed_grid_rad_s": speeds.tolist(),
        "summaries": summaries,
    }
    (args.output / "summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
