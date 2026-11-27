"""Diagnostic lens mapping using full 2x2 Jones data; no production replacement."""
from pathlib import Path
import json,csv
import numpy as np
from scipy.ndimage import label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).parent;OUT=B/'library_n22_longrun_20261018';OUT.mkdir(exist_ok=True)
U=np.array([[1,1],[1j,-1j]])/np.sqrt(2)
def scalar_field(pupil,quad,N=2048):
 canvas=np.zeros((N,N),complex);h,w=pupil.shape;canvas[N//2-h//2:N//2-h//2+h,N//2-w//2:N//2-w//2+w]=pupil*quad
 field=np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(canvas)))/N
 assert np.isclose(np.sum(abs(field)**2),np.sum(abs(pupil)**2),rtol=1e-10)
 return abs(field)**2

def evaluate(entries,name):
 entries=[e for e in entries if e['accepted_for_trial']]
 J=np.array([np.array(e['jones_real'])+1j*np.array(e['jones_imag']) for e in entries]);C=U.conj().T@J@U
 cp=C[:,1,0];cm=C[:,0,1];ap=C[:,0,0];am=C[:,1,1]
 targets=[np.load(B/'ideal_dhpsf'/f'{ch}_target_phase.npz') for ch in ['LCP','RCP']];mask=targets[0]['aperture'];pl,pr=[t['phase_rad'][mask] for t in targets]
 b=cp[:,None]*np.exp(-1j*pl)+cm.conj()[:,None]*np.exp(1j*pr)
 cost=2+abs(cp[:,None])**2+abs(cm[:,None])**2-2*abs(b)
 idx=np.argmin(cost,axis=0);theta=-np.angle(b[idx,np.arange(len(pl))])/2
 x,y=np.meshgrid(targets[0]['x_m'],targets[0]['y_m']);wl=532e-9;f=470e-6;dx=350e-9
 quad=np.exp(1j*np.pi*(x*x+y*y)/(wl*f));axis=np.fft.fftshift(np.fft.fftfreq(2048,dx))*wl*f;crop=abs(axis)<24e-6
 results=[];fig,axs=plt.subplots(2,3,figsize=(12,8),layout='constrained')
 for k,ch in enumerate(['LCP','RCP']):
  actual=(cp[idx]*np.exp(2j*theta) if k==0 else cm[idx]*np.exp(-2j*theta));co=ap[idx] if k==0 else am[idx]
  pupil=np.zeros(mask.shape,complex);pupil[mask]=actual;leak=np.zeros(mask.shape,complex);leak[mask]=co
  ideal=mask*np.exp(1j*targets[k]['phase_rad']);II=scalar_field(ideal,quad);IC=scalar_field(pupil,quad);IA=scalar_field(leak,quad)
  labs,_=label(II>=.05*II.max());energies=np.bincount(labs.ravel(),weights=II.ravel());energies[0]=0;ids=np.argsort(energies)[-2:];region=np.isin(labs,ids)
  err=np.angle(actual*np.exp(-1j*(pl if k==0 else pr)))
  results.append(dict(channel_label=ch,phase_rms_deg=float(np.sqrt(np.mean(err**2))*180/np.pi),cross_transmission=float(IC.sum()/mask.sum()),co_leakage=float(IA.sum()/mask.sum()),fixed_ideal_main_lobe_fraction=float(IC[region].sum()/mask.sum())))
  for ax,I,title in zip(axs[k],[II,IC,IC+IA],['Ideal phase','Mapped converted','Unfiltered intensity']):
   ax.imshow((I/II.max())[np.ix_(crop,crop)],origin='lower',extent=[axis[crop][0]*1e6,axis[crop][-1]*1e6]*2,cmap='magma',vmin=0,vmax=1);ax.set(title=f'{ch}: {title}',xlabel='x (um)',ylabel='y (um)')
 fig.suptitle(f'{name}: local full-Jones mapping + scalar Fresnel (diagnostic only)');fig.savefig(OUT/f'{name}_psf.png',dpi=160);plt.close(fig)
 np.savez_compressed(OUT/f'{name}_layout.npz',library_id=idx,rotation_rad=theta,aperture=mask,x_m=targets[0]['x_m'],y_m=targets[0]['y_m'])
 return dict(name=name,entry_count=len(entries),metrics=results,limitations=['Unrotated-post library rotated analytically; no rotated-neighbor Maxwell.','Coarse-grid trial coefficients; selected new posts not mesh validated.','No pixel detector, noise, measured material or chip decoder.','Channel labels follow target filenames; circular basis fixed in source manifest.'])

def main():
 base=json.loads((B/'library_n22_consolidated_20261018/library.json').read_text())['entries']
 reports=[evaluate(base,'baseline9')]
 gap=B/'library_n22_gapfill_20261018/results.json'
 if gap.exists():
  additions=json.loads(gap.read_text())['entries'];reports.append(evaluate(base+additions,'expanded_trial'))
 (OUT/'LENS_COMPARISON.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports),flush=True)
if __name__=='__main__':main()
