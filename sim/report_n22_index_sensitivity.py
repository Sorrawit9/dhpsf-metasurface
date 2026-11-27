"""Verify saved index-sensitivity outputs and generate a review report."""
import argparse
import json
import numpy as np

from validate_n22_index_sensitivity import (
    CASES, CHANNELS, CHIP, OPD_SCALE, OUT, ROOT, digest, read_json, write_json,
)


def verify_group(group, rows, folders):
    worst = 0.0
    for comparison in rows:
        row = comparison[group]
        tag = f"{row['case']}_{row['input']}_{row['channel']}"
        folder = OUT / folders[group]
        with np.load(folder / f'{tag}.npz') as data:
            error = data['recovered_phase_rad'] - data['input_phase_rad']
            np.testing.assert_allclose(error, data['error_rad'], atol=1e-12)
            assert abs(data['recovered_phase_rad'].mean()) < 1e-8
        rms = OPD_SCALE * float(np.sqrt(np.mean(error**2)))
        worst = max(worst, abs(rms - row['opd_rmse_nm']))
        fits = read_json(folder / f'{tag}_fits.json')
        assert len(fits) == row['apertures']
        assert sum(not fit['converged'] or fit['at_bound'] for fit in fits) == row['failed_fits']
    assert worst < 1e-9, worst
    return worst


def phase_delta(a, b):
    return float(np.rad2deg(np.angle(a * b.conjugate())))


def circular(row):
    basis = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    matrix = np.array(row['jones_real']) + 1j*np.array(row['jones_imag'])
    return basis.conj().T @ matrix @ basis


def sensitivity(index, nominal, changed):
    a, b = circular(nominal), circular(changed)
    indices = [(0, 1), (1, 0)]
    return {
        'n': index,
        'mean_cross_power_change_pp': 100 * float(np.mean([abs(b[i])**2 - abs(a[i])**2 for i in indices])),
        'mean_co_power_change_pp': 100 * float(np.mean(abs(np.diag(b))**2 - abs(np.diag(a))**2)),
        'max_cross_phase_change_deg': max(abs(phase_delta(b[i], a[i])) for i in indices),
        'complex_matrix_delta': float(np.linalg.norm(b - a)),
    }


def library_report(index):
    base = read_json(CHIP / 'library.json')['entries']
    counts = read_json(CHIP / 'layout_manifest.json')['shape_counts']
    folder = OUT / 'jones_dx12.5'
    rows = []
    for i, count in enumerate(counts):
        if not count:
            continue
        a = folder / f'n2.200_id{i:02d}' / 'entry.json'
        b = folder / f'n{index:.3f}_id{i:02d}' / 'entry.json'
        if not b.exists():
            continue
        nominal = read_json(a) if a.exists() else base[i]
        changed = read_json(b)
        rows.append(dict(library_id=i, width_nm=base[i]['width_nm'], length_nm=base[i]['length_nm'],
                         sites=count, duration_fs=changed['duration_fs'],
                         accepted=changed['accepted_for_trial'],
                         max_axis_energy_error=changed['max_axis_energy_error'],
                         temporal=changed['temporal_check'],
                         **sensitivity(index, nominal, changed)))
    write_json(OUT / 'jones_sensitivity.json', rows)
    return rows


def mesh_report(index):
    folder = OUT / 'jones_dx8.33333'
    coarse = OUT / 'jones_dx12.5'
    out = []
    for path in sorted(folder.glob(f'n{index:.3f}_id*/entry.json')):
        comparison = []
        i = read_json(path)['library_id']
        for directory in (coarse, folder):
            a = directory / f'n2.200_id{i:02d}' / 'entry.json'
            b = directory / f'n{index:.3f}_id{i:02d}' / 'entry.json'
            if b.exists() and (a.exists() or directory == coarse):
                if a.exists():
                    ar = read_json(a)
                else:
                    ar = read_json(CHIP / 'library.json')['entries'][i]
                br = read_json(b)
                comparison.append(dict(grid_nm=br['grid_nm'],
                                       accepted=ar['accepted_for_trial'] and br['accepted_for_trial'],
                                       **sensitivity(index, ar, br)))
        if len(comparison) == 2:
            out.append(dict(library_id=i, coarse=comparison[0], fine=comparison[1]))
    write_json(OUT / 'mesh_comparison.json', out)
    return out


def report():
    comparison = read_json(OUT / 'comparison.json')
    rows = comparison['results']
    expected = {(case, mode, channel) for case in CASES for mode, channel in CHANNELS}
    assert len(rows) == 12 and {(r['case'], r['input'], r['channel']) for r in rows} == expected
    folders = comparison.get('decoded_folders', dict(A='A_nominal', B='B_mismatch', C='C_recalibrated'))
    deltas = {group: verify_group(group, rows, folders) for group in ('A', 'B', 'C')}
    layout_hash = digest(CHIP / 'pillar_layout.npz')
    for folder in comparison['camera_folders']:
        manifest = read_json(OUT / folder / 'manifest.json')
        assert manifest['layout_sha256'] == layout_hash
        for filename, expected_hash in manifest['libraries'].items():
            assert digest(ROOT / filename) == expected_hash, filename
    library = library_report(comparison['index'])
    mesh = mesh_report(comparison['index'])
    assert len(library) == 11
    assert all(row['accepted'] for row in library) or comparison['rejected_changed']
    rejected = comparison['rejected_nominal'] or comparison['rejected_changed']
    noise_path = OUT / "noise_equal_incident.json"
    noise_record = read_json(noise_path) if noise_path.exists() else {}
    noise = noise_record.get('rows', []) if isinstance(noise_record,dict) and noise_record.get('camera_folders') == comparison['camera_folders'] else []
    tilt_path = OUT / "tilt_calibration.json"
    tilt = read_json(tilt_path) if tilt_path.exists() else {}
    if tilt.get('camera_folders') != comparison['camera_folders']:
        tilt = None
    lines = [
        '# DH-PSF n22 material-index sensitivity',
        '',
        f"n=2.20 nominal and n={comparison['index']:.2f} perturbed at 532 nm on the same physical layout.",
        'Local unit-cell Jones matrices propagated by scalar ASM at 470 µm with 1.67 µm camera pixels.',
        'A uses nominal images and reference. B uses perturbed images and nominal reference.',
        'C uses the exact B images and a perturbed reference.',
        '',
        f"Jones time/energy gates rejected nominal IDs {comparison['rejected_nominal']} and "
        f"perturbed IDs {comparison['rejected_changed']}.",
        'System results are provisional because at least one used matrix failed the gates.' if rejected
        else 'All used matrices passed the coarse-grid time and energy gates.',
        '',
        '| Wavefront | Input → readout | A RMS nm | B RMS nm | C RMS nm | B−C nm | C−A nm | Gain A/B/C | Failed fits A/B/C |',
        '|---|---|---:|---:|---:|---:|---:|---|---|',
    ]
    for r in rows:
        a, b, c = (r[key] for key in ('A','B','C'))
        gain = '/'.join('—' if x['gain'] is None else f"{x['gain']:.5f}" for x in (a,b,c))
        fits = '/'.join(str(x['failed_fits']) for x in (a,b,c))
        lines.append(f"| {r['case']} | {r['input']} → {r['channel']} | {a['opd_rmse_nm']:.4f} "
                     f"| {b['opd_rmse_nm']:.4f} | {c['opd_rmse_nm']:.4f} | {r['recalibration_reduction_nm']:.4f} "
                     f"| {r['remaining_change_nm']:.4f} | {gain} | {fits} |")
    lines.extend(['', 'Flat-control A and C are 0 by construction: each flat image is decoded against itself as the reference.',
                  'These rows check numerical consistency only; B is the informative flat-control value.',
                  'B−C and C−A compare RMS values. They do not decompose the underlying error field.',
                  'Gain uses the injected wavefront as an offline diagnostic.',
                  'LCP and RCP have different aperture sampling. Compare within the same channel first.',
                  '', '| ID | Dimensions nm | Sites | Cross Δ pp | Co Δ pp | Max cross phase Δ° | Accepted |',
                  '|---:|---|---:|---:|---:|---:|---|'])
    for r in library:
        lines.append(f"| {r['library_id']} | {r['width_nm']}×{r['length_nm']} | {r['sites']} "
                     f"| {r['mean_cross_power_change_pp']:+.3f} | {r['mean_co_power_change_pp']:+.3f} "
                     f"| {r['max_cross_phase_change_deg']:.3f} | {r['accepted']} |")
    unused = [i for i, count in enumerate(read_json(CHIP / 'layout_manifest.json')['shape_counts']) if not count]
    if unused:
        lines.extend(['', f"Library IDs {unused} have zero sites in this layout and were not simulated."])
    lines.extend(['', 'The report is a normal-incidence material sensitivity study. Measured film n/k, '
                  'finite-array coupling, angular Jones response and the detector stack were outside this model.'])
    ablation_path = OUT / 'jones_ablation.json'
    if ablation_path.exists():
        ablation = read_json(ablation_path)
        lines.extend(['', '## Jones magnitude and phase controls', '',
                      'Each control uses the nominal reference. These numerical interventions need not describe a realizable film.',
                      'The RMS values contain coherent interactions and cannot be added as independent terms.',
                      '', '| Wavefront | Input → readout | Magnitude only nm | Phase only nm | Full change nm |',
                      '|---|---|---:|---:|---:|'])
        for r, mag, phase in zip(rows, ablation['magnitude_only'], ablation['phase_only'], strict=True):
            assert all(r[k] == mag[k] == phase[k] for k in ('case','input','channel'))
            lines.append(f"| {r['case']} | {r['input']} → {r['channel']} | {mag['opd_rmse_nm']:.3f} "
                         f"| {phase['opd_rmse_nm']:.3f} | {r['B']['opd_rmse_nm']:.3f} |")
    flat_bias_path = OUT / 'flat_bias_analysis.json'
    if flat_bias_path.exists():
        flat_bias = read_json(flat_bias_path)
        by_key = {(r['case'], r['input'], r['channel']): r for r in rows}
        lines.extend(['', '## Spatial flat-reference bias', '',
                      '| Wavefront | Input → readout | Correlation of B−C with flat B map | B after flat bias subtraction nm | C RMS nm | A RMS nm |',
                      '|---|---|---:|---:|---:|---:|'])
        beaten = []
        for r in flat_bias:
            ref = by_key[(r['case'], r['input'], r['channel'])]
            sub, c_rms, a_rms = r['flat_bias_corrected_rmse_nm'], ref['C']['opd_rmse_nm'], ref['A']['opd_rmse_nm']
            if c_rms - sub > 0.5:
                beaten.append(f"{r['case']} {r['input']} → {r['channel']} ({sub:.2f} vs C {c_rms:.2f}, A {a_rms:.2f} nm)")
            lines.append(f"| {r['case']} | {r['input']} → {r['channel']} | {r['correlation']:.5f} "
                         f"| {sub:.3f} | {c_rms:.3f} | {a_rms:.3f} |")
        if beaten:
            lines.extend(['', 'Open issue: subtracting the flat B map gives a lower RMS than the full perturbed-reference '
                          'recalibration by more than 0.5 nm in ' + '; '.join(beaten) + '. '
                          'The C−A residual in this channel is therefore not explained by the flat-reference bias alone, '
                          'and its source (for example the reference fit itself) has not been identified.'])
    collection = comparison.get('flat_camera_collection', {})
    lines.extend(['', '## Camera collection under flat illumination', '',
                  '| Input | A (% incident) | C (% incident) |', '|---|---:|---:|'])
    for mode, power in collection.items():
        lines.append(f"| {mode} | {100*power['nominal_fraction']:.3f} | {100*power['perturbed_fraction']:.3f} |")
    lines.extend(['', '## Representative mesh checks', '',
                  '| ID | Cross Δ coarse/fine pp | Cross phase Δ coarse/fine deg | ‖ΔJ‖ coarse/fine | ‖ΔJ‖ grid change % | Fine time/energy gate |',
                  '|---:|---:|---:|---:|---:|---|'])
    grid_changes = []
    for row in mesh:
        coarse, fine = (row[key] for key in ('coarse','fine'))
        change = 100 * (fine['complex_matrix_delta'] / coarse['complex_matrix_delta'] - 1)
        grid_changes.append(abs(change))
        lines.append(f"| {row['library_id']} | {coarse['mean_cross_power_change_pp']:.3f} / "
                     f"{fine['mean_cross_power_change_pp']:.3f} | {coarse['max_cross_phase_change_deg']:.3f} / "
                     f"{fine['max_cross_phase_change_deg']:.3f} | {coarse['complex_matrix_delta']:.4f} / "
                     f"{fine['complex_matrix_delta']:.4f} | {change:+.1f} | {fine['accepted']} |")
    if mesh:
        lines.extend(['', 'The gate column is the time/energy check of each run, not a grid-convergence criterion.',
                      f"The index-induced Jones change ‖ΔJ‖ moves by up to {max(grid_changes):.1f}% between the 12.5 and "
                      '8.33 nm grids, so the per-shape sensitivities above carry a grid uncertainty of about that size. '
                      'The full-chip B and C values use the 12.5 nm library and were not repeated on the fine grid.'])
    if not mesh:
        lines.append('No completed matched coarse/fine index-pair available.')
    if tilt:
        lines.extend(['', '## Tilt-calibration transfer to held-out curved inputs', '',
                      '| Input → readout | Wavefront | C RMS before/after nm |', '|---|---|---:|'])
        for row in tilt['rows']:
            for fit in row['blind_curved_checks']:
                lines.append(f"| {row['input']} → {row['channel']} | {fit['case']} | "
                             f"{fit['before_nm']:.3f} / {fit['after_nm']:.3f} |")
    if noise:
        lines.extend(['', '## Shot/read-noise check at equal modeled incident flux', '',
                      'The nominal flat peak sets the common exposure scale within each input mode.',
                      'The nominal and perturbed images retain their actual relative brightness.',
                      'Each entry is the mean ± sample SD over 3 noise seeds.',
                      'Failed fits are non-converged or at-bound fits. High-residual fits passed convergence but exceed the '
                      'image-fit residual flag; the fraction is over all apertures of the 3 seeds.',
                      '', '| Nominal peak e⁻ | Input → readout | Wavefront | A RMS nm | C RMS nm | A/C failed fits | A/C high-residual fits % |',
                      '|---:|---|---|---:|---:|---|---|'])
        high_fraction = {}
        for peak in sorted({row['nominal_peak_e'] for row in noise}):
            for mode, channel in CHANNELS:
                for case in ('defocus', 'astigmatism'):
                    groups = [[r for r in noise if (r['nominal_peak_e'],r['input'],r['channel'],r['case'],r['group'])
                               == (peak,mode,channel,case,g)] for g in ('A','C')]
                    if not all(len(g) == 3 for g in groups):
                        continue
                    stats = [(float(np.mean([r['opd_rmse_nm'] for r in g])),
                              float(np.std([r['opd_rmse_nm'] for r in g], ddof=1))) for g in groups]
                    failures = '/'.join(str(sum(r['failed_fits'] for r in g)) for g in groups)
                    high = [100 * sum(r['high_residual_fits'] for r in g) / sum(r['apertures'] for r in g) for g in groups]
                    high_fraction.setdefault(peak, []).extend(high)
                    lines.append(f"| {peak} | {mode} → {channel} | {case} | {stats[0][0]:.2f} ± {stats[0][1]:.2f} "
                                 f"| {stats[1][0]:.2f} ± {stats[1][1]:.2f} | {failures} | {high[0]:.0f} / {high[1]:.0f} |")
        for peak, values in sorted(high_fraction.items()):
            if min(values) > 50:
                lines.extend(['', f"At {peak} e⁻, {min(values):.0f}–{max(values):.0f}% of fits are high-residual in every "
                              'case. This level is below the regime where the spot-pair fit is reliable, and the A/C '
                              'differences there mostly lie within about two seed SDs. Treat the '
                              f"{peak} e⁻ rows as a low-light failure indicator, not as a calibration comparison."])
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(OUT / 'verification.json', {'decoded_cases': len(rows) * 3, 'max_recomputed_rms_difference_nm': deltas,
                                          'layout_sha256': layout_hash, 'library_shapes': len(library)})
    if noise:
        actual_noise = {(r['group'], r['case'], r['input'], r['channel'], r['nominal_peak_e'], r['seed']) for r in noise}
        expected_noise = {(g, c, m, ch, p, s) for g in ('A','C') for c in ('defocus','astigmatism')
                          for m, ch in CHANNELS for p in (100,1000) for s in (17,29,43)}
        assert actual_noise == expected_noise and len(noise) == len(expected_noise)
    if tilt:
        assert len(tilt['rows']) == 4
        assert all(len(row['tilts']) == 4 and len(row['blind_curved_checks']) == 2 for row in tilt['rows'])
    print('VERIFIED', len(rows) * 3, 'decoded cases,', len(noise), 'noise cases,', len(mesh), 'mesh pairs', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library-only', action='store_true')
    parser.add_argument('--index', type=float, default=2.25)
    args = parser.parse_args()
    if args.library_only:
        for row in library_report(args.index):
            print(json.dumps(row))
    else:
        report()
