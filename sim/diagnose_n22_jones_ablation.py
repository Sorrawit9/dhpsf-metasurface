"""Separate circular Jones coefficient magnitudes and phases in optical controls."""
from pathlib import Path

import numpy as np

from validate_n22_index_sensitivity import (
    OUT, decode_group, digest, load_camera, load_library, read_json, render, write_json,
)


def main():
    result = read_json(OUT / 'comparison.json')
    original, ref_sources, _ = load_library(2.20, reuse_nominal=True)
    changed, new_sources, _ = load_library(result['index'])
    basis = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    a = basis.conj().T @ original @ basis
    c = basis.conj().T @ changed @ basis
    reference = load_camera(OUT / result['camera_folders'][0], 'flat_control')
    controls = {
        'magnitude_only': np.abs(c) * np.exp(1j*np.angle(a)),
        'phase_only': np.abs(a) * np.exp(1j*np.angle(c)),
    }
    out = {}
    for tag, matrix in controls.items():
        sources = {'nominal': ref_sources, 'perturbed': new_sources,
                   'intervention': tag, 'script_sha256': digest(Path(__file__))}
        folder = render(tag, basis @ matrix @ basis.conj().T, sources)
        out[tag] = decode_group(tag, reference, folder)
        write_json(OUT / 'jones_ablation.json', out)


if __name__ == '__main__':
    main()

