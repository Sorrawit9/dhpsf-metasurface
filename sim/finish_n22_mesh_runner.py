from pathlib import Path
p=Path(r'C:\Users\User\Downloads\dhpsf_research\unitcell_sim\run_n22_mesh_spotcheck.py')
s=p.read_text()
old="    print('YEE_VALIDATION_INVOCATION_COMPLETE',flush=True)"
new='''    coarse=json.loads((B/'library_n22_consolidated_20261018/library.json').read_text())['entries']
    checks=[]
    for summary in summaries:
        w,l=summary['shape'];c=next(r for r in coarse if (r['width_nm'],r['length_nm'])==(w,l));f=summary['last']
        power=max(abs(c[k]-f[k]) for k in ['transmission_x','transmission_y','cross_plus_to_minus','cross_minus_to_plus'])
        phase=max(abs((c[k]-f[k]+180)%360-180) for k in ['phase_x_deg','phase_y_deg'])
        temporal=summary['temporal']
        checks.append(dict(shape_nm=[w,l],max_mesh_power_change=power,max_mesh_phase_change_deg=phase,
            fine_time_check=temporal,fine_energy_error=f['max_axis_energy_error'],fine_raw_overshoot=f['raw_power_overshoot'],
            coarse_conversion=c['cross_power_mean'],fine_conversion=f['cross_power_mean'],
            representative_mesh_gate_passed=bool(power<.02 and phase<5 and temporal and temporal['passed'] and not f['raw_power_overshoot'])))
    result=dict(status='COMPLETE_REPRESENTATIVE_MESH_COMPARISON',checks=checks,
        criteria=dict(max_mesh_power_change=.02,max_mesh_phase_change_deg=5),
        limitation='Two representative shapes only; not all-nine convergence or asymptotic convergence proof.')
    (out/'MESH_COMPARISON.json').write_text(json.dumps(result,indent=2))
    lines=['# Representative mesh spot checks','', '| Shape | Coarse conversion % | Fine conversion % | Max power change pp | Max phase change deg | Passed |','|---|---:|---:|---:|---:|---|']
    for c in checks:lines.append(f"| {c['shape_nm']} | {100*c['coarse_conversion']:.4f} | {100*c['fine_conversion']:.4f} | {100*c['max_mesh_power_change']:.4f} | {c['max_mesh_phase_change_deg']:.4f} | {c['representative_mesh_gate_passed']} |")
    lines+=['',result['limitation']]
    (out/'REPORT.md').write_text('\\n'.join(lines))
    print('MESH_COMPARISON '+json.dumps(result),flush=True)
'''
assert old in s;s=s.replace(old,new);p.write_text(s)
