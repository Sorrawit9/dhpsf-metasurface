"""One additional 6.25 nm diagnosis when the 8.33 nm representative check fails."""
from pathlib import Path
b=Path(__file__).parent;s=(b/'run_n22_mesh_spotcheck.py').read_text()
s=s.replace("dx=350/42;label='dx833'","dx=6.25;label='dx625'")
s=s.replace("out=B/'library_n22_mesh_spotcheck_20261018'/label","out=B/'library_n22_mesh_refinement_20261018'/label")
s=s.replace("cases=[(75,250),(125,200)]","checks=json.loads((B/'library_n22_mesh_spotcheck_20261018/dx833/MESH_COMPARISON.json').read_text())['checks']\n    cases=[tuple(c['shape_nm']) for c in checks if not c['representative_mesh_gate_passed']][:1]\n    assert cases, 'No failed representative requiring refinement'")
s=s.replace("coarse=json.loads((B/'library_n22_consolidated_20261018/library.json').read_text())['entries']","coarse=[s['last'] for s in json.loads((B/'library_n22_mesh_spotcheck_20261018/dx833/LAST_RUN.json').read_text())]")
s=s.replace("'Two representative shapes only; not all-nine convergence or asymptotic convergence proof.'","'One failed representative refined to 6.25nm and compared to 8.33nm; not certification of the coarse library.'")
(b/'run_n22_mesh_refinement.py').write_text(s)
print('Prepared single-case finer diagnostic branch')
