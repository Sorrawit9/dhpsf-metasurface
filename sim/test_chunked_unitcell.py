"""Regression: continuing the full state must reproduce the ordinary solve."""
import numpy as np
import io
import jax
import jax.numpy as jnp
from loguru import logger
from run_unitcell import build,flux
from chunked_unitcell import advance,restore_leaves

logger.remove()
solve,epsilon,_,_=build(12.5,80,'circular')
expected=tuple(np.asarray(v) for v in solve(epsilon('pillar',100,225)))
objects,arrays,cfg,key,epsilon=build(12.5,80,'circular',return_setup=True)
arrays=arrays.aset('inv_permittivities',epsilon('pillar',100,225)).reset()
onepass=jax.tree.map(lambda a:jnp.array(a,copy=True),arrays)
step=jax.jit(lambda a,s,e:advance(a,s,e,objects,cfg,key),donate_argnums=(0,))
mid=cfg.time_steps_total//2
_,arrays=step(arrays,jnp.int32(0),jnp.int32(mid))
leaves,structure=jax.tree.flatten(arrays)
buffer=io.BytesIO();np.savez_compressed(buffer,**{f'a{i}':np.asarray(v) for i,v in enumerate(leaves)})
buffer.seek(0)
with np.load(buffer) as saved:
    arrays=jax.tree.unflatten(structure,restore_leaves(saved,leaves))
_,arrays=step(arrays,jnp.int32(mid),jnp.int32(cfg.time_steps_total))
actual=[np.asarray(arrays.detector_states[k]['phasor']) for k in ['upstream','transmitted','xz']]
actual.append(np.asarray(jnp.max(jnp.abs(arrays.fields.E))))
_,single=step(onepass,jnp.int32(0),jnp.int32(cfg.time_steps_total))
for i,k in enumerate(['upstream','transmitted','xz']):
    np.testing.assert_array_equal(actual[i],np.asarray(single.detector_states[k]['phasor']))
# Different JIT wrappers may round float32 differently. Compare the physical
# observables as well as global phasor norm, rather than tiny individual values.
for a,b in zip(actual,expected):
    error=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))
    assert error<5e-6,error
relative_flux_error=abs(flux(actual[1])/flux(expected[1])-1)
assert relative_flux_error<1e-6,relative_flux_error
print('Relative transmitted-flux error:',relative_flux_error,flush=True)
print('CHUNK_CONTINUATION_MATCHES_ORDINARY_SOLVE',flush=True)
