from pathlib import Path
b=Path(r'C:\Users\User\Downloads\dhpsf_research\unitcell_sim')
s=(b/'run_n22_gapfill.py').read_text()
s=s.replace('"""Bounded full-Jones n=2.2 phase-gap trial, with unchanged trial acceptance thresholds."""','"""Exact-geometry 6.25nm checks of accepted gap-fill posts, with adaptive temporal gates."""')
s=s.replace("OUT=B/'library_n22_gapfill_20261018'","OUT=B/'library_n22_newposts_mesh_20261020'")
s=s.replace('CASES=[(75,212.5),(125,237.5),(100,212.5),(112.5,250)]',"CASES=[(75,212.5),(125,237.5),(112.5,250)]\nGRID=6.25")
s=s.replace('from full_jones_metrics import extract_full,compare_full','from full_jones_metrics import extract_full,compare_full,flux')
s=s.replace("n=2.2,grid_nm=12.5,cases_nm=CASES", "n=2.2,grid_nm=GRID,cases_nm=CASES")
a=s.index("  rationale=['75x212.5:");e=s.index("  acceptance=",a)
s=s[:a]+"  rationale=['Check the three accepted gap-fill geometries on exact-geometry finer grid; all dimensions are integer multiples of 6.25nm.'],\n"+s[e:]
s=s.replace("'Candidate success not assumed.'","'Fine-grid and temporal validation evaluated separately.'")
a=s.index("  p=OUT/f'reference_{pol}.npz'");e=s.index("  def make_step",a)
s=s[:a]+'''  p=OUT/f'reference_{pol}.npz'
  if not p.exists():
   solve,eps,_,_=build(GRID,80,pol)
   uniform=tuple(np.asarray(v) for v in solve(staggered_inverse_permittivity(eps('homogeneous'))))
   bare=tuple(np.asarray(v) for v in solve(staggered_inverse_permittivity(eps('bare'))))
   sinc=flux(uniform[0]);T=flux(bare[1])/sinc;R=-flux(bare[0]-uniform[0])/sinc
   assert abs(T+R-1)<.001 and abs(T-4*1.46/(1+1.46)**2)<.002
   assert float(uniform[3])<1e-4 and float(bare[3])<1e-4
   np.savez_compressed(p,upstream=uniform[0],bare_e=bare[1][0,0,0 if pol=='x' else 1].mean(),bare_T=T,incident_flux=sinc,bare_R=R,bare_transmitted=bare[1])
   del solve,eps,uniform,bare
  refs.append(dict(np.load(p)))
  obj,template,cfg,key,epsilon=build(GRID,6400,pol,return_setup=True)
''' +s[e:]
s=s.replace("n=2.2,grid_nm=12.5,temporal_check=temporal", "n=2.2,grid_nm=GRID,temporal_check=temporal")
s=s.replace("max_power_change=.005,max_phase_change_deg=2,max_axis_energy_error=.005,no_power_overshoot=True", "max_power_change=.005,max_phase_change_deg=2,max_axis_energy_error=.005,no_power_overshoot=True")
s=s.replace("Single coarse grid. Gap-fill geometries require mesh checks before being called mesh validated. No chip replacement.", "6.25nm fine-grid run. A separate comparison against the exact same 12.5nm geometries is required. No chip replacement.")
s=s.replace("# n=2.2 gap-fill trial", "# n=2.2 new-post fine-grid check")
s=s.replace("dict(status='COMPLETE_GAPFILL_TRIAL',completed_cases=len(entries),accepted_count=sum(e['accepted_for_trial'] for e in entries))", "dict(status='COMPLETE_NEWPOST_FINE_RUNS',completed_cases=len(entries),accepted_count=sum(e['accepted_for_trial'] for e in entries))")
s=s.replace(" print('GAPFILL_COMPLETE',flush=True)",''' coarse=json.loads((B/'library_n22_gapfill_20261018/results.json').read_text())['entries']
 checks=[]
 for fine in entries:
  c=next(r for r in coarse if (r['width_nm'],r['length_nm'])==(fine['width_nm'],fine['length_nm']))
  power=max(abs(c[k]-fine[k]) for k in ['transmission_x','transmission_y','cross_plus_to_minus','cross_minus_to_plus'])
  phase=max(abs((c[k]-fine[k]+180)%360-180) for k in ['phase_x_deg','phase_y_deg'])
  cross=max(abs(complex(fine['jones_real'][0][1],fine['jones_imag'][0][1]))/max(fine['amplitude_y'],1e-30),abs(complex(fine['jones_real'][1][0],fine['jones_imag'][1][0]))/max(fine['amplitude_x'],1e-30))
  checks.append(dict(shape_nm=[fine['width_nm'],fine['length_nm']],coarse_grid_nm=12.5,fine_grid_nm=GRID,max_mesh_power_change=power,max_mesh_phase_change_deg=phase,off_diagonal_relative_amplitude=cross,coarse_converted_power=c['cross_power_mean'],fine_converted_power=fine['cross_power_mean'],fine_time_gate=fine['accepted_for_trial'],mesh_gate_passed=bool(c['accepted_for_trial'] and fine['accepted_for_trial'] and power<.02 and phase<5 and cross<1e-4)))
 result=dict(status='COMPLETE_NEWPOST_MESH_COMPARISON',checks=checks,criteria=dict(max_power_change=.02,max_phase_change_deg=5,off_diagonal_relative_amplitude_max=1e-4),limitations=['Two-grid agreement at declared tolerance, not asymptotic convergence proof.','No rotated-post or neighbor validation.','No production chip replacement.'])
 write(OUT/'MESH_COMPARISON.json',result)
 write(OUT/'STATUS.json',dict(status='COMPLETE_NEWPOST_MESH_COMPARISON',completed_cases=len(entries),mesh_pass_count=sum(c['mesh_gate_passed'] for c in checks)))
 print('NEWPOST_MESH_COMPLETE '+json.dumps(result),flush=True)
''')
assert 'build(12.5' not in s
(b/'run_n22_newposts_mesh.py').write_text(s)
print('Prepared 6.25nm exact-geometry checks, three candidates; unchanged numerical thresholds.')
