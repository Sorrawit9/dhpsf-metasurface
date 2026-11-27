"""Replay the n22 baseline and compare fixed-layout material-index runs."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'index_sensitivity_n22'
CHIP = ROOT / 'full_chip_n22_dx125_20261024'
BASELINE = ROOT / 'system_validation_n22_20261024'
CASES = ('flat_control', 'defocus', 'astigmatism')
CHANNELS = (('LCP', 'LCP'), ('LP', 'LCP'), ('LP', 'RCP'), ('RCP', 'RCP'))
OPD_SCALE = 532 / (2 * np.pi)


def metrics(truth, recovered, error_x, error_y):
    error = recovered - truth
    phase_energy = float(np.vdot(truth, truth).real)
    gain = float(np.vdot(truth, recovered).real / phase_energy) if phase_energy else None
    residual = error if gain is None else recovered - gain * truth
    return {
        'opd_rmse_nm': float(OPD_SCALE * np.sqrt(np.mean(error**2))),
        'opd_peak_to_valley_error_nm': float(OPD_SCALE * np.ptp(error)),
        'gradient_rmse_rad_per_um': float(np.sqrt(np.mean(error_x**2 + error_y**2))),
        'gain': gain,
        'shape_rmse_nm': float(OPD_SCALE * np.sqrt(np.mean(residual**2))),
    }


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_camera(folder, case):
    with np.load(folder / f'camera_{case}.npz') as data:
        return dict(data)


def decode(reference, image, axis, mode, channel, case, folder):
    from noisy_wavefront_recovery import recover_image
    from sim_wavefront_recovery import wavefront

    info, arrays, fits = recover_image(reference, image, axis, channel, case)
    x, y = np.meshgrid(arrays['axis_um'], arrays['axis_um'])
    _, gx, gy = wavefront(case, x, y)
    info.update(metrics(arrays['input_phase_rad'], arrays['recovered_phase_rad'],
                        arrays['gx'] - gx, arrays['gy'] - gy))
    info.update(case=case, input=mode, channel=channel,
                bound_fits=sum(fit['at_bound'] for fit in fits),
                nonconverged_fits=sum(not fit['converged'] for fit in fits))
    tag = f'{case}_{mode}_{channel}'
    np.savez_compressed(folder / f'{tag}.npz', **arrays)
    write_json(folder / f'{tag}_fits.json', fits)
    write_json(folder / f'{tag}.json', info)
    return info


def decode_group(name, reference, folder, verify=None):
    target = OUT / name
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in CASES:
        image = load_camera(folder, case)
        np.testing.assert_array_equal(image['camera_axis_um'], reference['camera_axis_um'])
        for mode, channel in CHANNELS:
            row = decode(reference[mode].copy(), image[mode].copy(), image['camera_axis_um'],
                         mode, channel, case, target)
            if verify is not None:
                verify(row)
            rows.append(row)
            print(name, case, mode, channel, f"{row['opd_rmse_nm']:.4f} nm", flush=True)
    write_json(target / 'results.json', rows)
    return rows


def baseline_check(row):
    path = BASELINE / f"{row['case']}_{row['input']}_{row['channel']}_0_0.json"
    saved = read_json(path)
    if round(saved['opd_rmse_nm'], 4) != round(row['opd_rmse_nm'], 4) or row['failed_fits']:
        raise ValueError(f'Baseline decode differs from {path}: {row}')


def load_library(index, grid=12.5, require_accepted=True, reuse_nominal=False):
    original = read_json(CHIP / 'library.json')['entries']
    counts = read_json(CHIP / 'layout_manifest.json')['shape_counts']
    folder = OUT / f'jones_dx{grid:g}'
    used = [(i, row) for i, row in enumerate(original) if counts[i]]
    files = [folder / f'n{index:.3f}_id{i:02d}' / 'entry.json' for i, _ in used]
    matrices = np.zeros((len(original), 2, 2), complex)
    rejected = []
    sources = {}
    for (i, old), path in zip(used, files):
        if reuse_nominal and not path.exists():
            matrices[i] = np.array(old['jones_real']) + 1j*np.array(old['jones_imag'])
            sources[str((CHIP / 'library.json').relative_to(ROOT))] = digest(CHIP / 'library.json')
            continue
        row = read_json(path)
        sources[str(path.relative_to(ROOT))] = digest(path)
        if (row['library_id'], row['n'], row['width_nm'], row['length_nm'], row['grid_nm']) != (
            i, index, old['width_nm'], old['length_nm'], grid
        ):
            raise ValueError(f'Wrong material, geometry, or grid in {path}')
        if not row['accepted_for_trial']:
            rejected.append(i)
        matrices[i] = np.array(row['jones_real']) + 1j*np.array(row['jones_imag'])
    if require_accepted and rejected:
        raise ValueError(f'Unaccepted Jones entries at n={index}: {rejected}')
    if not np.isfinite(matrices).all():
        raise ValueError(f"Non-finite Jones matrix at n={index}")
    return matrices, sources, rejected


def render(label, matrices, sources, cases=CASES, wavefront_fn=None):
    import validate_n22_system as system
    import sim_full_chip as chip

    wavefront_fn = system.wavefront if wavefront_fn is None else wavefront_fn
    layout = CHIP / 'pillar_layout.npz'
    manifest = dict(layout_sha256=digest(layout), libraries=sources, wavelength_nm=532,
                    distance_um=chip.F, grid=chip.N, camera_pixel_um=chip.PIXEL,
                    pipeline_sha256={module.__name__: digest(Path(module.__file__))
                                     for module in (system, chip)},
                    wavefront_sha256=digest(ROOT / 'sim_wavefront_recovery.py'),
                    asm_sha256=digest(ROOT / 'audit_whole_lens_efficiency.py'))
    manifest_key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    folder = OUT / f'{label}_{manifest_key}'
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / 'manifest.json', manifest)
    if all((folder / f'camera_{case}.npz').exists() for case in cases):
        return folder
    system.OUT = folder
    with np.load(layout) as data:
        axis, ids, theta = (data[name] for name in ('axis_um', 'library_id', 'rotation_rad'))
    transfer = chip.asm_transfer(chip.N, chip.PITCH*1e-6)
    circular = system.U.conj().T @ matrices @ system.U
    for case in cases:
        print('FORWARD', label, case, flush=True)
        system.forward(case, wavefront_fn(case, axis[None, :], axis[:, None])[0],
                       transfer, circular, ids, theta)
    del transfer, ids, theta
    gc.collect()
    return folder


def analyze(index, allow_provisional, reuse_nominal):
    nominal, nominal_sources, rejected_nominal = load_library(2.20, require_accepted=not allow_provisional, reuse_nominal=reuse_nominal)
    changed, changed_sources, rejected_changed = load_library(index, require_accepted=not allow_provisional)
    folder_a = render('camera_n220', nominal, nominal_sources)
    folder_b = render(f'camera_n{index:.2f}', changed, changed_sources)
    reference_a = load_camera(folder_a, 'flat_control')
    reference_b = load_camera(folder_b, 'flat_control')
    incident_area = read_json(CHIP / 'layout_manifest.json')['width_um']**2
    collection = {mode: {'nominal_fraction': float(reference_a[mode].sum(dtype=np.float64)/incident_area),
                         'perturbed_fraction': float(reference_b[mode].sum(dtype=np.float64)/incident_area)}
                  for mode in ('LCP', 'LP', 'RCP')}
    run_key = folder_b.name.rsplit('_',1)[-1]
    decoded_folders = {group: f'{label}_{run_key}' for group, label in
                       [('A','A_nominal'),('B','B_mismatch'),('C','C_recalibrated')]}
    groups = {
        'A': decode_group(decoded_folders['A'], reference_a, folder_a),
        'B': decode_group(decoded_folders['B'], reference_a, folder_b),
        'C': decode_group(decoded_folders['C'], reference_b, folder_b),
    }
    rows = []
    for a, b, c in zip(*groups.values()):
        key = {name: a[name] for name in ('case', 'input', 'channel')}
        if any(any(other[name] != value for name, value in key.items()) for other in (b, c)):
            raise ValueError('Mismatched groups')
        va, vb, vc = (row['opd_rmse_nm'] for row in (a, b, c))
        rows.append(dict(**key, A=a, B=b, C=c, mismatch_increase_nm=vb-va,
                         recalibration_reduction_nm=vb-vc, remaining_change_nm=vc-va))
    write_json(OUT / 'comparison.json', dict(index=index, results=rows,
               rejected_nominal=rejected_nominal, rejected_changed=rejected_changed,
               camera_folders=[folder_a.name, folder_b.name], decoded_folders=decoded_folders,
               flat_camera_collection=collection))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['baseline', 'replay-forward', 'analyze'])
    parser.add_argument('--index', type=float, default=2.25)
    parser.add_argument('--allow-provisional', action='store_true')
    parser.add_argument('--reuse-nominal', action='store_true')
    args = parser.parse_args()
    if args.stage == 'baseline':
        decode_group('baseline_replay', load_camera(BASELINE, 'flat_control'),
                     BASELINE, verify=baseline_check)
    elif args.stage == 'replay-forward':
        nominal = CHIP / 'library.json'
        entries = read_json(nominal)['entries']
        matrices = np.array([np.array(row['jones_real'])+1j*np.array(row['jones_imag']) for row in entries])
        folder = render('camera_original', matrices, {nominal.name: digest(nominal)})
        values = decode_group('baseline_forward', load_camera(folder, 'flat_control'), folder)
        old = {(row['case'], row['input'], row['channel']): row for row in read_json(OUT / 'baseline_replay' / 'results.json')}
        for row in values:
            saved = old[row['case'], row['input'], row['channel']]
            row['delta_nm'] = row['opd_rmse_nm'] - saved['opd_rmse_nm']
        write_json(OUT / 'forward_replay_comparison.json', values)
        if max(abs(row['delta_nm']) for row in values) > .01:
            raise ValueError('Forward replay differs from saved images by more than 0.01 nm')
    else:
        analyze(args.index, args.allow_provisional, args.reuse_nominal)


if __name__ == '__main__':
    main()
