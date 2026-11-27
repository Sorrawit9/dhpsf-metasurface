"""Continue complete FDTDX states without resetting sources, PML or DFT sums."""
from fdtdx.fdtd.fdtd import custom_fdtd_forward
import numpy as np
import jax.numpy as jnp

def restore_leaves(saved,template_leaves):
    restored=[]
    for i,leaf in enumerate(template_leaves):
        value=saved[f'a{i}']
        if value.shape!=np.shape(leaf):raise ValueError(f'Checkpoint leaf {i} shape mismatch')
        if isinstance(leaf,(int,float,bool)):restored.append(type(leaf)(value.item()))
        else:restored.append(jnp.asarray(value,dtype=leaf.dtype))
    return restored

def advance(arrays,start,end,objects,cfg,key):
    return custom_fdtd_forward(arrays=arrays,objects=objects,config=cfg,key=key,
        reset_container=False,record_detectors=True,start_time=start,end_time=end,show_progress=False)
