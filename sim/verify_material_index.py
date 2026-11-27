"""Re-extract material sweep powers from saved electromagnetic phasors."""
import json,hashlib
import numpy as np
from material_index_sweep import OUT,B,case_tag,compare,CRITERIA

def power(p):
    v=np.asarray(p)[0,0]
    return float(np.mean(.5*np.real(v[0]*np.conj(v[3])-v[1]*np.conj(v[2]))))

def main():
    final=json.loads((OUT/'results.json').read_text());assert final['status']=='COMPLETE'
    cpu=json.loads((OUT/'cpu_runtime.json').read_text());assert len(cpu['allowed_cpu_ids'])==8
    stage_rows={};count=0;overshoots=[]
    for stage in ['screen400','long800','fine400']:
        folder=OUT/stage;cfg=json.loads((folder/'config.json').read_text());ref=np.load(folder/'reference.npz')
        validation=json.loads((folder/'reference_validation.json').read_text())
        assert abs(validation['energy_balance']-1)<.001
        stage_rows[stage]=[]
        for n,w,h in cfg['cases']:
            tag=case_tag(n,w,h);row=json.loads((folder/(tag+'.json')).read_text());raw=np.load(folder/(tag+'.npz'))
            T=power(raw['transmitted'])/float(ref['incident_flux'])
            R=-power(raw['upstream']-ref['upstream'])/float(ref['incident_flux'])
            E=raw['transmitted'][0,0,:2].mean(axis=(1,2,3));tx,ty=E/ref['bare_e']
            c=(tx-ty)/2;a=(tx+ty)/2
            cp=float(T*abs(c)**2/(abs(c)**2+abs(a)**2));ap=float(T*abs(a)**2/(abs(c)**2+abs(a)**2))
            assert np.isclose(T,row['transmission'],atol=1e-6) and np.isclose(R,row['reflection'],atol=1e-6)
            assert np.isclose(cp,row['cross_power'],atol=1e-6) and np.isclose(ap,row['co_power'],atol=1e-6)
            assert np.isclose(cp/T,row['converted_fraction_of_transmitted'],atol=1e-6)
            retardance=float(np.angle(tx/ty,deg=True));phase=float(np.angle(c,deg=True))
            assert abs((retardance-row['retardance_deg']+180)%360-180)<1e-4
            assert abs((phase-row['converted_phase_deg']+180)%360-180)<1e-4
            assert np.isclose(cp+ap,T,atol=1e-7)
            assert row['n']==n and row['grid_nm']==cfg['grid_nm'] and row['duration_fs']==cfg['duration_fs']
            dx=cfg['grid_nm']
            assert row['post_voxel_count']==round(w/dx)*round(h/dx)*round(1000/dx)
            assert np.isfinite(cp) and np.isfinite(ap) and cp>=0 and ap>=0
            if T>1:overshoots.append(dict(stage=stage,n=n,shape_nm=[w,h],transmission=T,cross_power=cp))
            assert row['screen_pass']==bool(abs(T+R-1)<.005 and row['final_max_e']<.02)
            stage_rows[stage].append(row);count+=1
    assert len(stage_rows['screen400'])==6 and len(stage_rows['long800'])==len(stage_rows['fine400'])==3
    for w,h in [(100.,250.),(100.,225.)]:
        rows=[r for r in stage_rows['screen400'] if (r['width_nm'],r['length_nm'])==(w,h)]
        assert len(set(r['post_voxel_count'] for r in rows))==1,'Geometry changed with n'
    for check in final['selected_checks']:
        key=lambda r:(r['n'],r['width_nm'],r['length_nm'])==(check['n'],check['width_nm'],check['length_nm'])
        s=next(r for r in stage_rows['screen400'] if key(r));l=next(r for r in stage_rows['long800'] if key(r));f=next(r for r in stage_rows['fine400'] if key(r))
        tc=compare(s,l,.005,2.);mc=compare(s,f,.02,5.)
        assert tc==check['temporal'] and mc==check['mesh']
        assert check['accepted_for_unitcell_comparison']==bool(tc['passed'] and mc['passed'])
        assert f['post_voxel_count']==8*s['post_voxel_count'],'Fine-grid geometry not preserved'
    pupil=B/'leakage_search_20261015/design/effective_chip_pupil.npz'
    old=json.loads((B/'wavefront_recovery_20261015/VERIFICATION.json').read_text())['source_sha256']['effective_chip_pupil.npz']
    assert hashlib.sha256(pupil.read_bytes()).hexdigest()==old
    qualified=[r for r in final['selected_checks'] if r['accepted_for_unitcell_comparison']]
    summary=dict(status='PASS_REEXTRACTED_RAW_FIELD_METRICS',raw_runs_checked=count,cores=8,
        qualified=[dict(n=r['n'],width_nm=r['width_nm'],length_nm=r['length_nm'],fine_cross_power=r['fine']['cross_power']) for r in qualified],
        original_chip_preserved=True,material_index_measured=False,
        raw_transmission_above_unity=overshoots,
        scope='Controlled unit-cell index comparison with finite time/grid screens, not full-library or whole-chip qualification.')
    (OUT/'VERIFICATION.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
