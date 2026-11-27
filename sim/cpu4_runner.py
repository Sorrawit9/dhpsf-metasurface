"""Run a simulation on four allowed CPU processors before JAX initializes."""
from pathlib import Path
import os,sys,json,runpy
import psutil

if len(sys.argv)<2:raise SystemExit('Usage: cpu4_runner.py SCRIPT [arguments]')
process=psutil.Process()
available=process.cpu_affinity()
assert len(available)>=4, 'Fewer than four CPUs are available.'
chosen=available[:4]
process.cpu_affinity(chosen)
assert process.cpu_affinity()==chosen
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='4'
physical=psutil.cpu_count(logical=False);logical=psutil.cpu_count(logical=True)
record=dict(pid=os.getpid(),physical_cores_reported=physical,logical_cpus_reported=logical,
            allowed_cpu_ids=chosen,affinity_verified=True,
            note='On this host physical/logical counts are both 20; the four selected CPU IDs represent four cores. Affinity is enforced before importing JAX.')
root=Path(__file__).parent
(root/'cpu4_runtime.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print('CPU4 '+json.dumps(record),flush=True)
script=Path(sys.argv[1])
if not script.is_absolute():script=root/script
sys.argv=[str(script),*sys.argv[2:]]
sys.path.insert(0,str(script.parent))
runpy.run_path(str(script),run_name='__main__')

