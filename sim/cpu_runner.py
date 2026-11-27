"""Run a simulation on all available CPU processors before JAX initializes."""
from pathlib import Path
import os,sys,json,runpy
import psutil

if len(sys.argv)<2:raise SystemExit('Usage: cpu_runner.py SCRIPT [arguments]')
process=psutil.Process()
available=process.cpu_affinity()
assert available, 'No CPUs are available.'
chosen=available
process.cpu_affinity(chosen)
assert process.cpu_affinity()==chosen
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]=str(len(chosen))
physical=psutil.cpu_count(logical=False);logical=psutil.cpu_count(logical=True)
record=dict(pid=os.getpid(),physical_cores_reported=physical,logical_cpus_reported=logical,
            allowed_cpu_ids=chosen,affinity_verified=True,
            note='On this host physical/logical counts are both 20; all available CPU IDs are enabled. Affinity is enforced before importing JAX.')
root=Path(__file__).parent
(root/'cpu_runtime.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print('CPU ALL '+json.dumps(record),flush=True)
script=Path(sys.argv[1])
if not script.is_absolute():script=root/script
sys.argv=[str(script),*sys.argv[2:]]
sys.path.insert(0,str(script.parent))
runpy.run_path(str(script),run_name='__main__')

