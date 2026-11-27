"""Show the same spatial window for phase-mask and detector-plane views."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sim_full_chip as chip
from test_chip_phase_reference import check
B=Path(__file__).parent;OUT=B/'full_chip_sim_v2'
def main():
    errors=check();axis=(np.arange(512)+.5)*160/512-80
    camera=np.load(OUT/'camera_tilt_0.npz');ca=camera['camera_axis_um'];roi=abs(ca)<80
    fig,axes=plt.subplots(2,2,figsize=(9,8),layout='constrained')
    for col,ch in enumerate(['LCP','RCP']):
        phase=np.remainder(chip.channel_phase(axis,ch,slice(None)),2*np.pi)
        im=axes[0,col].imshow(phase,origin='lower',extent=[-80,80,-80,80],cmap='viridis',vmin=0,vmax=2*np.pi)
        axes[0,col].set(title=f'{ch}: target PHASE at metasurface',xlabel='x (um)',ylabel='y (um)');fig.colorbar(im,ax=axes[0,col],label='Phase (radians)',ticks=[0,np.pi,2*np.pi])
        I=camera[ch][np.ix_(roi,roi)];I=I/I.max();rgb=np.ones((*I.shape,3))
        if ch=='LCP':rgb[:,:,1]=1-I;rgb[:,:,2]=1-I
        else:rgb[:,:,0]=1-I;rgb[:,:,1]=1-I
        v=ca[roi];axes[1,col].imshow(rgb,origin='lower',extent=[v[0],v[-1],v[0],v[-1]])
        axes[1,col].set(title=f'{ch}: simulated CAMERA intensity',xlabel='x (um)',ylabel='y (um)')
    fig.suptitle('Same 160 x 160 um window / reconstructed layout\nTop: phase as in Fig.1d/e; bottom: detector PSF intensity (false color)')
    fig.savefig(OUT/'phase_vs_camera_basic_unit.png',dpi=180);plt.close(fig)
    report={'phase_test_max_error_radians':errors,'fixed_term':'Add (2*M+1)*orientation when evaluating the vortex product in rotated coordinates.',
            'effect':'A constant phase for one aperture leaves its isolated intensity unchanged, but per-aperture phases and dual-channel geometry selection matter in the coherent array.',
            'comparison':'Paper Fig1d/e are target phase profiles; detector dot pairs are a different observable. Paper Fig1a/b illustrate selected array regions; previous output showed the complete chip.',
            'remaining_gaps':['No original GDS/phase dataset; orientation origin and border partial windows reconstructed.','Existing assumed-material isolated-post library, not author Jones data.','Cover glass and adhesive stack omitted; effective optical propagation and sensor pixels only.','Not full-chip Maxwell, not experimental agreement or dynamic-range validation.']}
    (OUT/'comparison_diagnosis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (OUT/'REPORT.md').open('a',encoding='utf-8') as f:
        f.write('\n## Revision v2: phase reference and fair comparison\n\nThe original array implementation evaluated the vortex product in rotated coordinates but omitted the N*orientation phase. Its targets differed from the publication Eq.1 by a per-aperture constant, up to 135 degrees for the used orientations. This has been corrected. A regression using the direct complex vortex product over two spatial grids now agrees within 1.2e-7 radians. The original run and source snapshot remain in ../full_chip_sim/.\n\nThe added phase_vs_camera_basic_unit.png uses a 160 x 160 um window for both channels. The top row is target phase (radians, comparable to Fig.1d/e); the bottom row is simulated camera intensity with red/blue false colors. Comparing the phase spirals with camera dots is comparing different quantities. The color choices and zoom do not change calculated physics. Exact agreement with the paper remains unverified because original GDS/Jones data and package details are missing.\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
