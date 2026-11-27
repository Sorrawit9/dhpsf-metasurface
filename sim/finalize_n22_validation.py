"""Wait for the authorized screening run, then rebuild the review bundle once.

Never starts or restarts a simulation and never changes scientific criteria.
"""
from pathlib import Path
import time,json,sys,subprocess
B=Path(__file__).parent;P=B/'physics_screen_n22_20261024';O=B/'system_validation_n22_20261024'
while True:
    s=json.loads((P/'STATUS.json').read_text()) if (P/'STATUS.json').exists() else {}
    if s.get('stage') in ['COMPLETE_SCREENING','FAILED']:
        code=subprocess.call([sys.executable,'report_n22_validation.py'],cwd=B)
        (O/'FINALIZATION.json').write_text(json.dumps(dict(physics_stage=s.get('stage'),report_exit_code=code,finished=True),indent=2))
        raise SystemExit(code)
    time.sleep(20)
