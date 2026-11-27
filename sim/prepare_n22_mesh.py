from pathlib import Path
import shutil
b=Path(r'C:\Users\User\Downloads\dhpsf_research\unitcell_sim')
s=(b/'run_yee_validation.py').read_text()
s=s.replace('"""Controlled validation of electric-component-aligned material assignment."""','"""Fine-grid spot checks of consolidated n=2.2 trial; separate outputs."""')
s=s.replace("dx=350/42 if args.grid833 else 12.5;label='dx833' if args.grid833 else 'dx125'","dx=350/42;label='dx833'")
s=s.replace("out=B/'yee_validation_20261016'/label;out.mkdir(parents=True,exist_ok=True)","out=B/'library_n22_mesh_spotcheck_20261018'/label;out.mkdir(parents=True,exist_ok=True)")
s=s.replace("cases={'both':[(200,200),(100,225)],'square':[(200,200)],'rect':[(100,225)]}[args.case]","cases=[(75,250),(125,200)]")
s=s.replace("np.savez_compressed(folder/f'checkpoint_{pol}.tmp.npz',step=start,","np.savez_compressed(folder/f'checkpoint_{pol}.tmp.npz',step=start,")
s=s.replace("(out/'LAST_RUN.json').write_text(json.dumps(summaries,indent=2))","(out/'LAST_RUN.json').write_text(json.dumps(summaries,indent=2))\n    (out/'STATUS.json').write_text(json.dumps(dict(status='COMPLETE_SPOTCHECK_RUNS',cases_nm=cases,requested_durations_fs=args.durations),indent=2))")
(b/'run_n22_mesh_spotcheck.py').write_text(s)
out=b/'library_n22_mesh_spotcheck_20261018'/'dx833';out.mkdir(parents=True,exist_ok=True)
for pol in ['x','y']:
 src=b/'yee_validation_20261016'/'dx833'/f'reference_{pol}.npz'
 assert src.exists()
 dst=out/src.name
 if not dst.exists():shutil.copy2(src,dst)
print('Fine-grid spot-check runner ready; using existing validated references')
