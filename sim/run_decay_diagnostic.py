"""Record residual energy and field envelopes for the approved single-cell case."""
from pathlib import Path
import json,time
import numpy as np
import jax.numpy as jnp
import psutil
from loguru import logger
from run_unitcell import build,flux
from material_index_sweep import replace_pillar_index
from decay_monitor import LABELS,summarize_decay

B=Path(__file__).parent;OUT=B/'decay_diagnostic_20261015'

def main():
    logger.remove();OUT.mkdir(exist_ok=True)
    assert len(psutil.Process().cpu_affinity())==8
    manifest=dict(grid_nm=12.5,total_duration_fs=6400,n=2.2,shape_nm=[100,225],cores=8,
        sample_stride=10,energy='Positive sum of .5*(epsilon*E^2+H^2), normalized solver units; excludes PML; time-staggered Yee fields.',
        question='Does residual field energy decay, or is small final field only an oscillation trough?',
        diagnostic_window_ps=.1,diagnostic_squared_field_ratio_threshold=1e-5,
        threshold_note='Diagnostic threshold relative to recorded peak, not the legacy absolute field gate or identical to Meep probe criterion.')
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    if not (OUT/'control.json').exists():
        solve,eps,_,_=build(12.5,80,'circular',decay_diagnostics=True)
        control=tuple(np.asarray(v) for v in solve(eps('bare')))
        reference=np.load(B/'material_index_20261015/long800/reference.npz')
        t=flux(control[1])/float(reference['incident_flux'])
        error=abs(t-float(reference['bare_T']))
        assert error<1e-6, error
        np.savez_compressed(OUT/'control.npz',metrics=control[4])
        (OUT/'control.json').write_text(json.dumps(dict(transmission=t,baseline_transmission_error=error,final_max_e=float(control[3])),indent=2))
        print('CONTROL_PASS '+str(error),flush=True)
        del solve,eps,control
    if not (OUT/'trace.npz').exists():
        solve,eps,_,cfg=build(12.5,6400,'circular',decay_diagnostics=True)
        start=time.perf_counter()
        result=tuple(np.asarray(v) for v in solve(jnp.asarray(replace_pillar_index(eps('pillar',100,225),2.2))))
        times=np.arange(len(result[4]))*10*float(cfg.time_step_duration)*1e12
        np.savez_compressed(OUT/'trace.npz',time_ps=times,metrics=result[4],upstream=result[0],transmitted=result[1],xz=result[2])
        (OUT/'runtime.json').write_text(json.dumps(dict(runtime_s=time.perf_counter()-start,
            final_max_e=float(result[3]),sample_count=len(times),dt_fs=float(cfg.time_step_duration)*1e15),indent=2))
        print('TRACE_SAVED',flush=True)
    raw=np.load(OUT/'trace.npz');t=raw['time_ps'];m=raw['metrics'];assert m.shape==(len(t),len(LABELS))
    assert np.isfinite(m).all()
    curves={}
    for i in range(5):curves[LABELS[i]]=summarize_decay(t,m[:,i]**2 if i<3 else m[:,i])
    previous=json.loads((B/'material_time_20261015/time6400/n2.2_100x225.json').read_text())
    ref=np.load(B/'material_index_20261015/long800/reference.npz')
    trans=flux(raw['transmitted'])/float(ref['incident_flux'])
    refl=-flux(raw['upstream']-ref['upstream'])/float(ref['incident_flux'])
    assert abs(trans-previous['transmission'])<1e-6
    assert abs(refl-previous['reflection'])<1e-6
    late=t>=3.2;dt=(t[1]-t[0])*1e-12
    probes=m[late,5:8].astype(float);probes-=probes.mean(axis=0)
    spectrum=np.sum(abs(np.fft.rfft(probes*np.hanning(len(probes))[:,None],axis=0))**2,axis=1)
    freq=np.fft.rfftfreq(len(probes),dt);carrier=299792458/532e-9
    idx=int(np.argmax(spectrum[1:])+1)
    band=(freq>.95*carrier)&(freq<1.05*carrier)
    fraction=float(spectrum[band].sum()/spectrum.sum())
    narrow=(freq>.99*carrier)&(freq<1.01*carrier)
    narrow_fraction=float(spectrum[narrow].sum()/spectrum.sum())
    windows=curves['energy_interior']['window_max'];centers=np.array(curves['energy_interior']['window_centers_ps'])
    late_env=np.array(windows)[centers>=1.6]
    summary=dict(transmission=trans,reflection=refl,reference_phasor_agreement=True,
        curves=curves,late_probe_spectral_peak_THz=float(freq[idx]/1e12),
        late_probe_peak_wavelength_nm=float(299792458/freq[idx]*1e9),
        late_probe_fraction_in_5percent_band_around_532nm= fraction,
        late_probe_fraction_in_1percent_band_around_532nm=narrow_fraction,
        late_energy_window_increases=int(np.sum(np.diff(late_env)>0)),
        last_window_interior_E_squared_ratio=curves['max_E_interior']['last_window_over_peak'],
        last_window_post_E_squared_ratio=curves['max_E_post']['last_window_over_peak'],
        last_window_interior_energy_ratio=curves['energy_interior']['last_window_over_peak'],
        diagnostic_field_threshold_pass=bool(curves['max_E_interior']['last_window_over_peak']<1e-5),
        limitations=['Sparse two-point probe spectra do not identify every spatial mode.',
            'Energy uses normalized Yee fields and is a decay diagnostic, not an exact energy conservation integral.',
            'One grid and one geometry only; mesh convergence and film index are not established.'])
    (OUT/'results.json').write_text(json.dumps(summary,indent=2))
    np.savetxt(OUT/'trace.csv',np.column_stack([t,m]),delimiter=',',header=','.join(['time_ps']+LABELS),comments='')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
    for label,title in [('max_E_all','All domain'),('max_E_interior','Outside PML'),('max_E_post','Inside post')]:
        c=curves[label];axs[0].semilogy(c['window_centers_ps'],np.maximum(np.array(c['window_max'])/c['peak'],1e-16),label=title)
    axs[0].axhline(1e-5,color='k',ls=':');axs[0].set(ylabel='Window max |E|^2 / peak',xlabel='Total time (ps)',title='0.1 ps windows remove oscillation troughs');axs[0].legend()
    for label,title in [('energy_interior','Outside PML'),('energy_post','Inside post')]:
        c=curves[label];axs[1].semilogy(c['window_centers_ps'],np.maximum(np.array(c['window_max'])/c['peak'],1e-16),label=title)
    axs[1].set(ylabel='Window max energy / peak',xlabel='Total time (ps)',title='Residual energy diagnostic');axs[1].legend()
    axs[2].semilogy(freq/1e12,np.maximum(spectrum/spectrum.max(),1e-16),label=f'Peak: {299792458/freq[idx]*1e9:.1f} nm')
    axs[2].axvline(carrier/1e12,color='r',ls='--',label='532 nm')
    axs[2].set(xlabel='Frequency (THz)',ylabel='Relative power spectrum',title='Post probe: 3.2 to 6.4 ps',xlim=(520,590),ylim=(1e-12,2));axs[2].legend()
    for ax in axs:ax.grid(alpha=.2)
    fig.suptitle('Residual-field test / n=2.2 / post 100 x 225 nm / 12.5 nm grid / 8 cores')
    fig.savefig(OUT/'decay.png',dpi=160);plt.close(fig)
    text=['# Residual-field diagnostic','',f'Last 0.1 ps interior squared-field / peak: {summary["last_window_interior_E_squared_ratio"]:.8g}',
        f'Last 0.1 ps interior energy / peak: {summary["last_window_interior_energy_ratio"]:.8g}',
        f'Late probe strongest wavelength: {summary["late_probe_peak_wavelength_nm"]:.3f} nm',
        f'Late probe spectral fraction within +/-5% frequency of 532 nm: {fraction:.8g}',
        f'Late probe spectral fraction within +/-1% frequency of 532 nm: {narrow_fraction:.8g}',
        f'Late energy envelope increases: {summary["late_energy_window_increases"]}',
        'Original 6.4 ps transmission and reflection reproduced within 1e-6.', '',*summary['limitations']]
    (OUT/'REPORT.md').write_text('\n'.join(text))
    print('DECAY_COMPLETE '+json.dumps({k:v for k,v in summary.items() if k not in ['curves','limitations']}),flush=True)

if __name__=='__main__':main()
