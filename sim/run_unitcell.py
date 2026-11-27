"""Exploratory FDTDX unit-cell simulations, not a validated fabrication design.

Normal incidence from fused silica into air. Isotropic, lossless assumed indices.
Pillars are unrotated; swapped widths provide the other principal polarization.
Transmission phase is relative to a bare silica/air interface at the same plane.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import fdtdx
from loguru import logger

ROOT = Path(__file__).parent
N_SILICA = 1.46
N_SIN = 2.0
WL = 532e-9
PITCH = 350e-9
HEIGHT = 1000e-9
INTERFACE_Z = 1100e-9
DOMAIN_Z = 3500e-9
SHAPES = [(100, 200), (200, 100), (150, 250), (250, 150), (200, 200)]


def build(dx_nm, duration_fs, polarization='x', periods=(1,1), decay_diagnostics=False, return_setup=False):
    dx = dx_nm * 1e-9
    cfg = fdtdx.SimulationConfig(
        time=duration_fs * 1e-15, grid=fdtdx.UniformGrid(spacing=dx),
        backend='cpu', dtype=jnp.float32, courant_factor=.95,
    )
    volume = fdtdx.SimulationVolume(
        name='volume', partial_real_shape=(PITCH*periods[0], PITCH*periods[1], DOMAIN_Z),
        material=fdtdx.Material(permittivity=N_SILICA**2),
    )
    objects = [volume]
    constraints = []
    bounds, bc = fdtdx.boundary_objects_from_config(
        fdtdx.BoundaryConfig.from_uniform_bound(
            thickness=round(300e-9/dx),
            override_types={k: 'periodic' for k in ('min_x','max_x','min_y','max_y')},
        ), volume,
    )
    objects.extend(bounds.values()); constraints.extend(bc)
    wc = fdtdx.WaveCharacter(wavelength=WL)
    source_specs = [('source_x', (1,0,0), 0.0, 1.0)]
    if polarization == 'y':
        source_specs = [('source_y', (0,1,0), 0.0, 1.0)]
    if polarization in ('circular','circular_reverse'):
        source_specs = [('source_x',(1,0,0),0.0,2**-.5),
                        ('source_y',(0,1,0),(-1 if polarization=='circular_reverse' else 1)*np.pi/2,2**-.5)]
    for name, vector, phase, amplitude in source_specs:
        source = fdtdx.UniformPlaneSource(
            name=name, partial_grid_shape=(None,None,1), direction='+',
            fixed_E_polarization_vector=vector, normalize_by_energy=False,
            wave_character=fdtdx.WaveCharacter(wavelength=WL, phase_shift=phase),
            amplitude=amplitude,
            temporal_profile=fdtdx.GaussianPulseProfile(
                center_wave=wc, spectral_width=fdtdx.WaveCharacter(frequency=4e13),
            ),
        )
        objects.append(source)
        constraints.extend([source.same_size(volume,axes=(0,1)),
                            source.place_at_center(volume,axes=(0,1)),
                            source.set_grid_coordinates(axes=(2,),sides=('-',),coordinates=(round(600e-9/dx),))])
    for name, z in [('upstream',850e-9), ('transmitted',2700e-9)]:
        detector = fdtdx.PhasorDetector(
            name=name, partial_grid_shape=(None,None,1), wave_characters=(wc,),
            components=('Ex','Ey','Hx','Hy'), scaling_mode='pulse',
            reduce_volume=False, plot=False, dft_subsample=1,
        )
        objects.append(detector)
        constraints.extend([detector.same_size(volume,axes=(0,1)),
                            detector.place_at_center(volume,axes=(0,1)),
                            detector.set_grid_coordinates(axes=(2,),sides=('-',),coordinates=(round(z/dx),))])
    field = fdtdx.PhasorDetector(
        name='xz', partial_grid_shape=(None,1,None), wave_characters=(wc,),
        components=('Ex',), scaling_mode='pulse', reduce_volume=False, plot=False,
    )
    objects.append(field)
    constraints.extend([field.same_size(volume,axes=(0,2)),field.place_at_center(volume)])
    if decay_diagnostics:
        from decay_monitor import DecayDetector
        detector=DecayDetector(name='decay',partial_grid_shape=(None,None,None),
            exact_interpolation=False,switch=fdtdx.OnOffSwitch(interval=10),plot=False)
        objects.append(detector)
        constraints.extend([detector.same_size(volume),detector.place_at_center(volume)])
    key = jax.random.PRNGKey(0)
    objs, arrays, _, cfg, _ = fdtdx.place_objects(
        object_list=objects, config=cfg, constraints=constraints,key=key,
    )
    print(f'BUILD dx={dx_nm} nm grid={arrays.inv_permittivities.shape} steps={cfg.time_steps_total}',flush=True)

    @jax.jit
    def solve(inv_eps):
        initial=arrays.aset('inv_permittivities',inv_eps)
        _, final=fdtdx.run_fdtd(arrays=initial,objects=objs,config=cfg,key=key,show_progress=False)
        result=tuple(final.detector_states[k]['phasor'] for k in ('upstream','transmitted','xz')) + (jnp.max(jnp.abs(final.fields.E)),)
        if decay_diagnostics:
            result=result+(final.detector_states['decay']['metrics'],)
        return result

    dims=arrays.inv_permittivities.shape[1:]
    def epsilon(kind,w=0,h=0):
        eps=np.full(dims,N_SILICA**2,dtype=np.float32)
        if kind != 'homogeneous':
            eps[:,:,round(INTERFACE_Z/dx):]=1.0
        if kind == 'pillar':
            nx,ny,_=dims
            wx,wy=round(w*1e-9/dx),round(h*1e-9/dx)
            x0=(nx-wx)//2; y0=(ny-wy)//2
            eps[x0:x0+wx,y0:y0+wy,round(INTERFACE_Z/dx):round((INTERFACE_Z+HEIGHT)/dx)]=N_SIN**2
        return jnp.asarray(1/eps)[None]
    if return_setup:
        return objs,arrays,cfg,key,epsilon
    return solve,epsilon,dims,cfg


def flux(p):
    p=np.asarray(p)[0,0]
    return float(np.mean(.5*np.real(p[0]*np.conj(p[3])-p[1]*np.conj(p[2]))))


def mean_e(p):
    return complex(np.mean(np.asarray(p)[0,0,0]))


def run_grid(dx,duration,shapes,polarization='x'):
    solve,eps,dims,cfg=build(dx,duration,polarization)
    def run(kind,w=0,h=0):
        tick=time.perf_counter()
        result=tuple(np.asarray(a) for a in solve(eps(kind,w,h)))
        elapsed=time.perf_counter()-tick
        print(f'RUN dx={dx} {kind} {w}x{h} nm: {elapsed:.2f} s',flush=True)
        return result,elapsed
    uniform,_=run('homogeneous')
    bare,_=run('bare')
    s_inc=flux(uniform[0])
    inc_e = np.asarray(uniform[0])[0,0,:2].mean(axis=(1,2,3))
    same_basis = inc_e / np.linalg.norm(inc_e)
    opposite_basis = np.array([-same_basis[1].conjugate(), same_basis[0].conjugate()])
    if polarization == 'circular':
        ratio=inc_e[1]/inc_e[0]
        print(f'INPUT circular check Ey/Ex={ratio}',flush=True)
        assert abs(abs(ratio)-1)<.01 and abs(ratio.real)<.01, 'Input is not circular.'
    rows=[]
    def summarize(kind,w,h,result,seconds):
        upstream,transmitted,xz,tail=result
        reflected=upstream-uniform[0]
        t=mean_e(transmitted)/mean_e(bare[1])
        T=flux(transmitted)/s_inc
        R=-flux(reflected)/s_inc
        row=dict(kind=kind,width_x_nm=w,width_y_nm=h,grid_nm=dx,
                 transmission=T,reflection=R,energy_balance=T+R,
                 phase_relative_bare_deg=float(np.angle(t,deg=True)),
                 amplitude_relative_bare=abs(t),runtime_s=seconds,final_max_e=float(tail))
        if polarization == 'circular':
            out_e = np.asarray(transmitted)[0,0,:2].mean(axis=(1,2,3))
            co=abs(np.vdot(same_basis,out_e))**2
            cross=abs(np.vdot(opposite_basis,out_e))**2
            row.update(circular_cross_power=T*float(cross/(co+cross)),
                       circular_co_power=T*float(co/(co+cross)))
        rows.append(row)
        tag=f'{kind}_{w}_{h}_dx{dx:g}'
        np.savez_compressed(ROOT/f'{tag}.npz',upstream=upstream,transmitted=transmitted,xz=xz)
        print(json.dumps(row),flush=True)
        (ROOT/f'results_dx{dx:g}.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    summarize('bare',0,0,bare,0)
    for w,h in shapes:
        result,sec=run('pillar',w,h)
        summarize('pillar',w,h,result,sec)
    return rows


def main():
    global ROOT
    parser=argparse.ArgumentParser()
    parser.add_argument('--grid',nargs='+',type=float,default=[25,12.5])
    parser.add_argument('--duration',type=float,default=80)
    parser.add_argument('--all-shapes',action='store_true')
    parser.add_argument('--shapes',nargs='+')
    parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--polarization',choices=['x','circular'],default='x')
    args=parser.parse_args()
    logger.remove()
    ROOT=args.output
    ROOT.mkdir(exist_ok=True,parents=True)
    manifest=dict(wavelength_nm=532,pitch_nm=350,height_nm=1000,
                  silica_n=N_SILICA,sin_n=N_SIN,indices_are_assumed=True,
                  lossless=True,substrate_incidence=True,source_polarization=args.polarization,
                  pulse_spectral_sigma_hz=4e13,duration_fs=args.duration,
                  period_xy=True,pml_physical_thickness_nm=300,
                  fdtdx_source=str(Path(fdtdx.__file__).resolve()),jax_version=jax.__version__,
                  devices=[str(d) for d in jax.devices()],
                  note='Exploratory sample geometries; no optimization or fabrication qualification.')
    (ROOT/'config.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    rows=[]
    for dx in args.grid:
        shapes=SHAPES if dx==args.grid[0] or args.all_shapes else [(100,200),(200,100)]
        if args.shapes:
            shapes=[tuple(map(float,s.split('x'))) for s in args.shapes]
        assert all(60 <= w <= 270 and 60 <= h <= 270 for w,h in shapes)
        rows.extend(run_grid(dx,args.duration,shapes,args.polarization))
    with (ROOT/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (ROOT/'results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('DONE',flush=True)


if __name__=='__main__':
    main()
