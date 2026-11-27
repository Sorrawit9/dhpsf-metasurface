"""Analytic pixel-integrated shift controls at n22 camera sampling."""
from pathlib import Path
import json

import numpy as np
from scipy.special import erf

from wavefront_decoder import measure_shift

OUT = Path(__file__).resolve().parent / 'index_sensitivity_n22'


def gaussian_bins(edges, center, sigma):
    return np.diff(erf((edges - center) / (np.sqrt(2) * sigma)))


def image(edges, dx, dy, spacing, angle, sigma):
    x = spacing * np.cos(angle) / 2
    y = spacing * np.sin(angle) / 2
    return (
        np.outer(gaussian_bins(edges, y+dy, sigma), gaussian_bins(edges, x+dx, sigma))
        + .85*np.outer(gaussian_bins(edges, -y+dy, sigma), gaussian_bins(edges, -x+dx, sigma))
    )


def main():
    center = np.arange(-17, 18) * 1.67
    edges = (np.arange(36) - 17.5) * 1.67
    rows = []
    for spacing in (8., 15.5):
        for angle in (0., np.pi/4, np.pi/2):
            for sigma in (1., 1.5):
                ref = image(edges, 0, 0, spacing, angle, sigma)
                for dx, dy in ((0.,0.), (.3,0.), (-.7,0.), (1.2,0.), (-2.3,0.), (4.,0.),
                               (0.,1.2),(0.,-2.3), (2.3,-1.2), (-2.3,2.3)):
                    changed = image(edges, dx, dy, spacing, angle, sigma)
                    fit = measure_shift(ref.copy(), changed, center, center)
                    error = np.asarray(fit['shift_um']) - [dx, dy]
                    rows.append(dict(spacing_um=spacing, angle_deg=float(np.rad2deg(angle)), sigma_um=sigma,
                                     input_um=[dx,dy], error_um=error.tolist(), **fit))
    worst = max(rows, key=lambda row: np.linalg.norm(row['error_um']))
    assert all(row['converged'] and not row['at_bound'] for row in rows)
    data = dict(cases=len(rows), max_translation_error_um=float(np.linalg.norm(worst['error_um'])),
                max_case=worst, rows=rows)
    (OUT / 'shift_analytic_control.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in data.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()

