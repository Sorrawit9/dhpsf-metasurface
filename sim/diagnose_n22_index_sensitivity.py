"""Measure tilt calibration transfer and equal-incident-flux camera noise."""
import argparse
from pathlib import Path

import numpy as np

from noisy_wavefront_recovery import recover_image
from sim_wavefront_recovery import wavefront
from validate_n22_index_sensitivity import (
    CHANNELS, OUT, digest, load_camera, load_library, metrics, read_json, render, write_json,
)
from wavefront_decoder import recover_phase

K = 2 * np.pi / .532
TILTS = {
    'tilt_x_plus': (.35, 0.),
    'tilt_x_minus': (-.35, 0.),
    'tilt_y_plus': (0., .35),
    'tilt_y_minus': (0., -.35),
}
CURVED = ('defocus', 'astigmatism')


def tilt_wavefront(name, x, y):
    gx, gy = K * np.sin(np.deg2rad(TILTS[name]))
    return (gx*x + gy*y,)


def tilt_diagnostic(allow_provisional):
    comparison = read_json(OUT / 'comparison.json')
    index = comparison['index']
    matrices, sources, rejected = load_library(index, require_accepted=not allow_provisional)
    sources['tilt_definitions'] = TILTS
    sources['diagnostic_script_sha256'] = digest(Path(__file__))
    folder = render(f'tilts_n{index:.2f}', matrices, sources, tuple(TILTS), tilt_wavefront)
    probe_folder = OUT / comparison['camera_folders'][1]
    reference = load_camera(probe_folder, 'flat_control')
    images = {case: load_camera(folder, case) for case in TILTS}
    rows = []
    for mode, channel in CHANNELS:
        fits = []
        for case, image in images.items():
            info, arrays, _ = recover_image(reference[mode].copy(), image[mode].copy(),
                                             image['camera_axis_um'], channel, 'flat_control')
            truth = K * np.sin(np.deg2rad(TILTS[case]))
            measured = np.stack((arrays['gx'], arrays['gy']))
            fits.append(dict(case=case, input_gradient=truth.tolist(),
                             measured_gradient=measured.mean(axis=(1,2)).tolist(),
                             spatial_std=measured.std(axis=(1,2)).tolist(), failed_fits=info['failed_fits']))
        # Symmetric physical tilts fit a global 2x2 linear calibration and offset.
        regressors = np.asarray([x['measured_gradient'] + [1.] for x in fits])
        response = np.asarray([x['input_gradient'] for x in fits])
        calibration = np.linalg.lstsq(regressors, response, rcond=None)[0]
        curved = []
        for case in CURVED:
            path = OUT / comparison.get('decoded_folders', {}).get('C','C_recalibrated') / f'{case}_{mode}_{channel}.npz'
            with np.load(path) as arrays:
                x, y = np.meshgrid(arrays['axis_um'], arrays['axis_um'])
                _, tx, ty = wavefront(case, x, y)
                grad = np.stack((arrays['gx'], arrays['gy'], np.ones_like(x)), axis=-1) @ calibration
                gx, gy = np.moveaxis(grad, -1, 0)
                fixed = recover_phase(gx, gy, 80.)
                result = metrics(arrays['input_phase_rad'], fixed, gx-tx, gy-ty)
            old = read_json(path.with_suffix('.json'))
            curved.append(dict(case=case, before_nm=old['opd_rmse_nm'],
                               after_nm=result['opd_rmse_nm'], after_gain=result['gain']))
            print('TILT TRANSFER', case, mode, channel, old['opd_rmse_nm'],
                  result['opd_rmse_nm'], flush=True)
        rows.append(dict(input=mode, channel=channel, tilts=fits,
                         calibration=calibration.tolist(), blind_curved_checks=curved))
    write_json(OUT / 'tilt_calibration.json', dict(rejected_ids=rejected, camera_folders=comparison['camera_folders'], rows=rows))


def noise_diagnostic():
    summary = read_json(OUT / 'comparison.json')
    a, b = (OUT / name for name in summary['camera_folders'])
    reference_base, reference_new = (load_camera(folder, 'flat_control') for folder in (a, b))
    input_cases = {case: [load_camera(folder, case) for folder in (a, b)] for case in CURVED}
    rows = []
    for peak in (100, 1000):
        for mode, channel in CHANNELS:
            # Common per-input scale defines equal incident flux across indices.
            scale = peak / float(reference_base[mode].max())
            new_peak = float(reference_new[mode].max()) * scale
            for case, images in input_cases.items():
                for seed in (17, 29, 43):
                    for group, reference, image in zip(('A', 'C'), (reference_base, reference_new), images):
                        rng = np.random.default_rng(seed)
                        signal = np.maximum(image[mode].astype(float)*scale, 0.)
                        observed = rng.poisson(signal) + np.random.default_rng(seed + 1000).normal(0, 3, size=signal.shape)
                        info, _, _ = recover_image(reference[mode].astype(float)*scale, observed,
                                                   image['camera_axis_um'], channel, case)
                        rows.append(dict(group=group, input=mode, channel=channel, case=case,
                                         seed=seed, nominal_peak_e=peak, perturbed_peak_e=new_peak, **info))
                print('NOISE', peak, case, mode, channel, flush=True)
                write_json(OUT / 'noise_equal_incident.json', dict(camera_folders=summary['camera_folders'], rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['tilt', 'noise'])
    parser.add_argument('--allow-provisional', action='store_true')
    args = parser.parse_args()
    if args.stage == 'tilt':
        tilt_diagnostic(args.allow_provisional)
    else:
        noise_diagnostic()
