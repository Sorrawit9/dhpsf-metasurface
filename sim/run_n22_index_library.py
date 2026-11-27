"""Resumable fixed-geometry SiNx Jones sweep for the n22 chip."""
import argparse
import json
from pathlib import Path
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import psutil
from loguru import logger

from chunked_unitcell import advance, restore_leaves
from full_jones_metrics import compare_full, extract_full, flux
from material_index_sweep import replace_pillar_index
from run_unitcell import build
from yee_material import staggered_inverse_permittivity

ROOT = Path(__file__).resolve().parent
CHIP = ROOT / 'full_chip_n22_dx125_20261024'
OUT = ROOT / 'index_sensitivity_n22'
AXES = ('x', 'y')
DURATIONS = (800, 1600, 3200, 6400)
PILOT = (0, 4)


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def atomic_npz(path, **arrays):
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def reference(output, grid, pol):
    if grid == 12.5:
        source = ROOT / 'library_n22_yee_fulljones_20261016' / f'reference_{pol}.npz'
        with np.load(source) as data:
            return dict(data)
    path = output / f'reference_{pol}.npz'
    if not path.exists():
        solve, eps, _, _ = build(grid, 80, pol)
        uniform = tuple(np.asarray(v) for v in solve(staggered_inverse_permittivity(eps('homogeneous'))))
        bare = tuple(np.asarray(v) for v in solve(staggered_inverse_permittivity(eps('bare'))))
        incident = flux(uniform[0])
        transmission = flux(bare[1]) / incident
        reflection = -flux(bare[0] - uniform[0]) / incident
        if abs(transmission + reflection - 1) >= .001 or abs(transmission - 4*1.46/(1+1.46)**2) >= .002:
            raise ValueError(f'Bare-reference flux check failed at grid {grid} axis {pol}')
        if max(float(uniform[3]), float(bare[3])) >= 1e-4:
            raise ValueError(f'Bare-reference tail check failed at grid {grid} axis {pol}')
        atomic_npz(path, upstream=uniform[0], bare_e=bare[1][0, 0, AXES.index(pol)].mean(),
                   bare_T=transmission, bare_R=reflection, incident_flux=incident)
    with np.load(path) as data:
        return dict(data)


def simulation_models(grid, end):
    models = {}
    for pol in AXES:
        obj, template, cfg, key, eps = build(grid, end, pol, return_setup=True)
        step = jax.jit(partial(advance, objects=obj, cfg=cfg, key=key))
        models[pol] = template, cfg, eps, step
    return models


def simulate(case, n, width, length, models, refs, durations, grid, library_id, setup_end):
    case.mkdir(exist_ok=True)
    states = {}
    for pol, (template, cfg, eps, step) in models.items():
        inv = staggered_inverse_permittivity(replace_pillar_index(eps('pillar', width, length), n))
        arrays = template.aset('inv_permittivities', jnp.asarray(inv)).reset()
        saved_path = case / f'checkpoint_{pol}.npz'
        start = 0
        if saved_path.exists():
            with np.load(saved_path) as saved:
                if str(saved['case']) != case.name or float(saved['end_fs']) > setup_end:
                    raise ValueError(f'Mismatched checkpoint {saved_path}')
                leaves, tree = jax.tree.flatten(arrays)
                arrays = jax.tree.unflatten(tree, restore_leaves(saved, leaves))
                start = int(saved['step'])
            if not np.array_equal(np.asarray(arrays.inv_permittivities), inv):
                raise ValueError(f'Mismatched material {saved_path}')
        states[pol] = arrays, start

    history = []
    accepted = False
    comparison = None
    for duration in durations:
        runs = []
        for pol in AXES:
            path = case / f'{pol}_{duration}.npz'
            _, cfg, _, step = models[pol]
            target = round(duration * 1e-15 / float(cfg.time_step_duration))
            if not path.exists() or states[pol][1] < target:
                arrays, start = states[pol]
                stride = round(200e-15 / float(cfg.time_step_duration))
                if start > target:
                    raise ValueError(f'Missing earlier phasor snapshot {path}')
                while start < target:
                    end = target if target-start < stride*1.01 else start+stride
                    _, arrays = step(arrays, jnp.int32(start), jnp.int32(end))
                    jax.block_until_ready(arrays.fields.E)
                    start = end
                    print(f'{case.name} {pol} {start * float(cfg.time_step_duration)*1e15:.0f} fs', flush=True)
                atomic_npz(path, **{name: np.asarray(arrays.detector_states[name]['phasor'])
                                    for name in ('upstream', 'transmitted')})
                leaves = jax.tree.leaves(arrays)
                atomic_npz(case / f'checkpoint_{pol}.npz', case=case.name, end_fs=setup_end, step=start,
                           **{f'a{i}': np.asarray(value) for i, value in enumerate(leaves)})
                states[pol] = arrays, start
            with np.load(path) as saved:
                runs.append(dict(saved))
        result = extract_full(runs, refs)
        result['duration_fs'] = duration
        history.append(result)
        write_json(case / f'time{duration}.json', result)
        if len(history) >= 2:
            comparison = compare_full(history[-2], result)
            accepted = comparison['passed'] and not result['raw_power_overshoot']
            if accepted:
                break

    result = dict(history[-1], library_id=library_id, n=n, width_nm=width, length_nm=length,
                  grid_nm=grid, accepted_for_trial=accepted, temporal_check=comparison)
    write_json(case / 'entry.json', result)
    print(f'ENTRY {case.name} accepted={accepted}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ids', nargs='+', type=int)
    parser.add_argument('--indices', nargs='+', type=float, default=[2.20, 2.25])
    parser.add_argument('--grid', type=float, default=12.5, choices=[12.5, 350/42, 6.25])
    parser.add_argument('--extend-to', type=int, choices=[12800, 14400, 25600])
    parser.add_argument('--cores', type=int, default=8)
    parser.add_argument('--core-offset', type=int, default=0)
    args = parser.parse_args()
    process = psutil.Process()
    available = process.cpu_affinity()
    if args.cores < 1 or args.core_offset < 0 or args.core_offset + args.cores > len(available):
        parser.error("Invalid CPU affinity range")
    process.cpu_affinity(available[args.core_offset:args.core_offset + args.cores])
    logger.remove()
    entries = json.loads((CHIP / 'library.json').read_text())['entries']
    counts = json.loads((CHIP / 'layout_manifest.json').read_text())['shape_counts']
    ids = args.ids if args.ids is not None else [i for i, count in enumerate(counts) if count]
    if not all(0 <= i < len(counts) and counts[i] for i in ids):
        parser.error('Every requested ID must be present in the fixed layout')
    output = OUT / f'jones_dx{args.grid:g}'
    output.mkdir(parents=True, exist_ok=True)
    pending = []
    for n in args.indices:
        for i in ids:
            row = entries[i]
            case = output / f'n{n:.3f}_id{i:02d}'
            entry_path = case / 'entry.json'
            previous = json.loads(entry_path.read_text(encoding='utf-8')) if entry_path.exists() else None
            if previous is None or (args.extend_to and not previous['accepted_for_trial'] and previous['duration_fs'] < args.extend_to):
                pending.append((case, n, row['width_nm'], row['length_nm'], i))
    if not pending:
        return
    candidates = (12800, 14400, 25600)
    durations = DURATIONS + tuple(d for d in candidates if args.extend_to and d <= args.extend_to)
    refs = [reference(output, args.grid, pol) for pol in AXES]
    setup_end = durations[-1]
    models = simulation_models(args.grid, setup_end)
    for case, n, width, length, i in pending:
        simulate(case, n, width, length, models, refs, durations, args.grid, i, setup_end)


if __name__ == '__main__':
    main()
