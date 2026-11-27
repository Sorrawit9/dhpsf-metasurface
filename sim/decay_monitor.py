"""Small time traces, not stored full-field movies. No changes to Maxwell update."""
import numpy as np
import jax
import jax.numpy as jnp
from fdtdx.core.jax.pytrees import autoinit
from fdtdx.objects.detectors.detector import Detector

LABELS=['max_E_all','max_E_interior','max_E_post','energy_interior','energy_post',
        'probe_post_Ex','probe_post_Ey','probe_post_Ez','probe_air_Ex','probe_air_Ey','probe_air_Ez']

def field_metrics(E,H,inv_eps,post,pml):
    # Positive diagnostic in normalized solver units; Yee E/H are time staggered.
    density=.5*jnp.sum(E**2/inv_eps+H**2,axis=0)
    interior=(slice(None),slice(None),slice(pml,-pml))
    cx,cy,cz=[(s.start+s.stop)//2 for s in post]
    return jnp.concatenate((jnp.stack([jnp.max(jnp.abs(E)),
        jnp.max(jnp.abs(E[(slice(None),*interior)])),jnp.max(jnp.abs(E[(slice(None),*post)])),
        density[interior].sum(),density[post].sum()]),
        E[:,cx-1,cy-2,cz-3],E[:,cx-1,cy-2,min(post[2].stop+8,E.shape[-1]-1)]))

@autoinit
class DecayDetector(Detector):
    def _shape_dtype_single_time_step(self):
        return {'metrics':jax.ShapeDtypeStruct((len(LABELS),),self.dtype)}

    def update(self,time_step,E,H,state,inv_permittivity,inv_permeability):
        del inv_permeability
        dx=self._config.uniform_spacing()
        nx,ny,_=self.grid_shape
        wx,wy=round(100e-9/dx),round(225e-9/dx)
        post=(slice((nx-wx)//2,(nx-wx)//2+wx),slice((ny-wy)//2,(ny-wy)//2+wy),
              slice(round(1100e-9/dx),round(2100e-9/dx)))
        values=field_metrics(E,H,inv_permittivity,post,round(300e-9/dx))
        return {'metrics':state['metrics'].at[self._time_step_to_arr_idx[time_step]].set(values)}

def summarize_decay(time_ps,values,window_ps=.1):
    t=np.asarray(time_ps);v=np.asarray(values,dtype=float)
    peak=float(np.max(v));edges=np.arange(0,t[-1]+window_ps,window_ps)
    centers=[];maximum=[]
    for left,right in zip(edges[:-1],edges[1:]):
        mask=(t>=left)&(t<right)
        if mask.any():centers.append(float((left+right)/2));maximum.append(float(v[mask].max()))
    return dict(window_ps=window_ps,window_centers_ps=centers,window_max=maximum,
        peak=peak,last_window_over_peak=float(maximum[-1]/peak) if peak else 0.,
        finite_nonnegative=bool(np.isfinite(v).all() and (v>=0).all()))
