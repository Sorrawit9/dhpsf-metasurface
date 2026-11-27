"""Regenerate review page from actual saved system and physics screening data."""
from pathlib import Path
import json,base64,zipfile,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).parent;O=B/'system_validation_n22_20261024';P=B/'physics_screen_n22_20261024'

def main():
    r=json.loads((O/'results.json').read_text());checks=[]
    for x in r['runs']:
        tag=f"{x['case']}_{x['input']}_{x['channel']}_{x['peak_reference_electrons']:g}_{x['seed']}"
        with np.load(O/(tag+'.npz')) as g:
            err=g['recovered_phase_rad']-g['input_phase_rad'];assert np.allclose(err,g['error_rad'])
            rms=float(np.sqrt(np.mean(err**2))*532/(2*np.pi));assert abs(rms-x['opd_rmse_nm'])<1e-9
            assert abs(g['recovered_phase_rad'].mean())<1e-8
            checks.append(dict(case=tag,recomputed_opd_rmse_nm=rms))
    rng=np.random.default_rng(28);a=rng.poisson(100,size=200000)+rng.normal(0,3,size=200000)
    assert abs(a.mean()-100)<.2 and abs(a.var()-109)<1.5
    verify=dict(saved_array_checks=checks,shot_plus_read_variance_check=True,all_runs=len(checks),failed_fits=sum(x['failed_fits'] for x in r['runs']))
    (O/'verification.json').write_text(json.dumps(verify,indent=2))
    # Conservative projected bounding-box clearance, not a full corner-distance DRC.
    with np.load(B/'full_chip_n22_dx125_20261024/pillar_layout.npz') as g:
        ids=g['library_id'];t=g['rotation_rad'];w=g['width_nm'][ids];l=g['length_nm'][ids]
        hx=.5*(w*abs(np.cos(t))+l*abs(np.sin(t)));hy=.5*(w*abs(np.sin(t))+l*abs(np.cos(t)))
        gapx=float(np.min(350-hx[:,:-1]-hx[:,1:]));gapy=float(np.min(350-hy[:-1]-hy[1:]));ar=float(1000/min(w.min(),l.min()))
    geometry=dict(min_conservative_x_projected_gap_nm=gapx,min_conservative_y_projected_gap_nm=gapy,max_height_to_min_feature_ratio=ar,
        note='Conservative adjacent-cell projected bounding-box gaps. Not full lithography/etch DRC or measured process limits.')
    (O/'geometry_screen.json').write_text(json.dumps(geometry,indent=2))
    fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for i,ch in enumerate(['LCP','RCP']):
        with np.load(O/f'defocus_LP_{ch}_0_0.npz') as g:
            extent=[g['axis_um'][0],g['axis_um'][-1]]*2
            for ax,key,title in zip(axs[i],['input_phase_rad','recovered_phase_rad','error_rad'],['Input','Recovered','Error']):
                z=g[key]*532/(2*np.pi);lim=max(abs(z).max(),.001);im=ax.imshow(z,origin='lower',extent=extent,cmap='RdBu_r',vmin=-lim,vmax=lim);fig.colorbar(im,ax=ax,label='OPD (nm)');ax.set(title=f'LP / {ch}: {title}',xlabel='x (um)',ylabel='y (um)')
    fig.suptitle('Full-chip defocus recovery / piston removed / noiseless model calibration')
    fig.savefig(O/'recovered_defocus.png',dpi=155);plt.close(fig)
    physics=json.loads((P/'results.json').read_text()) if (P/'results.json').exists() else dict(status='RUNNING',entries=[])
    if (P/'ERROR.txt').exists():physics['status']='FAILED'
    def img(name):return '<img src="data:image/png;base64,'+base64.b64encode((O/name).read_bytes()).decode()+'">'
    table=''.join(f"<tr><td>{x['kind']}</td><td>{x['case']}</td><td>{x['input']}/{x['channel']}</td><td>{x['peak_reference_electrons']:g}</td><td>{x['mean_opd_rmse_nm']:.3f}</td><td>{x['failed_fits']}</td></tr>" for x in r['summary'] if x['input']=='LP')
    baseline=json.loads((B/'rotation_n22_20261022/dx125/100x225_rot0/entry.json').read_text())
    J0=np.array(baseline['jones_real'])+1j*np.array(baseline['jones_imag'])
    U=np.array([[1,1],[1j,-1j]])/np.sqrt(2)
    from rotated_material_trial import rotate_jones
    physics_summary=[]
    for x in physics['entries']:
        row=dict(name=x['name'],status=x['status'],accepted=x.get('accepted',False))
        d=x.get('measurements',{})
        row.update(conversion=d.get('cross_power_mean'),transmission_x=d.get('transmission_x'),transmission_y=d.get('transmission_y'),energy_error=d.get('max_axis_energy_error'))
        if d and not x['angle']:
            J=np.array(d['jones_real'])+1j*np.array(d['jones_imag']);C=U.conj().T@J@U
            pred=rotate_jones(J0,x['scene'][0].get('rotation_deg',0)) if x['kind']=='rotation' else J0
            if x['kind']=='neighbor':pred=np.array(x['predicted_jones_real'])+1j*np.array(x['predicted_jones_imag'])
            T=U.conj().T@pred@U
            row['cross_power_difference_pp']=float(100*max(abs(abs(C[1,0])**2-abs(T[1,0])**2),abs(abs(C[0,1])**2-abs(T[0,1])**2)))
            row['cross_phase_difference_deg']=float(max(abs(np.angle(C[1,0]/T[1,0],deg=True)),abs(np.angle(C[0,1]/T[0,1],deg=True))))
            row['comparison']='analytic rotation' if x['kind']=='rotation' else 'local Jones mean' if x['kind']=='neighbor' else 'unperturbed 100x225 reference'
            if x['kind'] in ['rotation','neighbor']:row['agrees_2pp_5deg']=bool(row['accepted'] and row['cross_power_difference_pp']<2 and row['cross_phase_difference_deg']<5)
        physics_summary.append(row)
    (O/'physics_summary.json').write_text(json.dumps(dict(status=physics['status'],entries=physics_summary,
        note='Reference baseline comes from the prior dx125 rotation run; references were acquired separately. Perturbed geometry differences are sensitivities, not errors. Oblique circular conversion is not inferred.'),indent=2))
    def fmt(x):return '—' if x is None else f'{x:.3f}'
    pt=''.join(f"<tr><td>{x['name']}</td><td>{x['status']}</td><td>{x['accepted']}</td><td>{fmt(100*x['conversion'] if x['conversion'] is not None else None)}</td><td>{fmt(x.get('cross_power_difference_pp'))}</td><td>{fmt(x.get('cross_phase_difference_deg'))}</td></tr>" for x in physics_summary)
    html=f'''<!doctype html><html lang="th"><meta charset="utf-8"><title>ตรวจระบบ metasurface n2.2</title>
<style>body{{font-family:"Leelawadee UI",sans-serif;max-width:1150px;margin:30px auto;line-height:1.8;padding:20px;color:#19384d}}img{{max-width:100%}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border:1px solid #ccd7de;padding:7px}}aside{{background:#fff0d0;padding:20px}}h1,h2{{color:#07556a}}</style>
<h1>ตรวจระบบทั้งแผ่น n=2.2</h1><p>ชุดอ่าน wavefront/noise/มุมเสาคลาดเคลื่อนครบ {len(r['runs'])} การอ่านผล ตรวจค่าซ้ำจากไฟล์ที่บันทึกแล้ว การ fit ไม่สำเร็จรวม {verify['failed_fits']} ครั้ง</p>
<h2>อ่าน wavefront กลับได้แค่ไหน</h2>{img('recovered_defocus.png')}<p>ใช้ภาพกล้องที่จำลองจากแผ่นใหม่ทั้งแผ่น calibration จากตัวแบบเดียวกัน และรู้ตำแหน่งคู่จุดล่วงหน้า ตัดเฉพาะ piston ไม่ลบ tilt/defocus เพื่อทำให้ผลดูดี</p>
<h2>ภาพรวมการทดสอบ</h2>{img('validation_summary.png')}<p>noise เป็น Poisson shot noise + read noise 3 electron; 3 seeds ต่อระดับสัญญาณ มุมเสาผิดเป็นความคลาดเคลื่อนอิสระรายต้น 1/2/5 องศา แต่ละระดับมี realization เดียว ความคลาดเคลื่อนที่สัมพันธ์กันเป็นพื้นที่อาจมีผลต่างออกไป ยังไม่ใช่ผลรับรองกระบวนการผลิต</p>
<table><tr><th>ชนิด</th><th>Wavefront/ข้อผิดพลาด</th><th>แสงเข้า/ช่องอ่าน</th><th>Peak e−</th><th>OPD RMS mean (nm)</th><th>Failed fits</th></tr>{table}</table>
<h2>ตรวจรูปทรงเบื้องต้น</h2><p>ช่องว่างจากกรอบฉายตามแกน x อย่างน้อย {gapx:.2f} nm และ y {gapy:.2f} nm เป็น lower bound แบบ conservative สำหรับเพื่อนบ้านติดกัน ไม่ใช่ผล DRC จากโรงงาน อัตราส่วนสูง/feature แคบสุดสูงสุด {ar:.2f}</p>
<h2>FDTD เฉพาะกรณีสำคัญ</h2><p>สถานะ: {physics['status']} · มีผลบันทึกแล้ว {len(physics['entries'])} กรณี ค่าที่ไม่ผ่านเกณฑ์จะไม่เปลี่ยนเป็นผ่าน และไม่แทนผลทุกเสาทั้งชิป ตารางเปรียบมุมหมุนกับสูตรหมุน เปรียบเพื่อนบ้านกับค่าเฉลี่ย Jones และเปรียบการเปลี่ยนขนาด/n กับเสาเดิม ดังนั้นความต่างของขนาด/n คือ sensitivity ไม่ใช่ numerical error ผลที่ไม่ผ่านเวลายังใช้ยืนยันตัวเลขไม่ได้</p><table><tr><th>กรณี</th><th>สถานะ</th><th>ผ่านเวลา/พลังงาน</th><th>Conversion %</th><th>กำลังต่าง pp</th><th>เฟสต่าง °</th></tr>{pt}</table><p>กรณีแสงเอียงรายงาน s/p transmission ใน JSON เท่านั้น ไม่ตีความ tangential Ex/Ey เป็น circular conversion มุม 9.4° นี้อยู่ในแก้ว มุมในอากาศต่างออกไปตาม Snell</p>
<aside>การทดสอบนี้ยังใช้วัสดุสมมติ n=2.2, k=0 ไม่ได้วัดฟิล์มจริง ต้องมี n/k ของฟิล์ม, SEM/AFM, ข้อจำกัด etch/lithography, optical stack และ calibration ของกล้องจากการทดลอง จึงจะยืนยันการผลิต/การใช้งานจริงได้ อ่านรายการใน MATERIAL_AND_FABRICATION.md</aside>
<p>นี่เป็น numerical screening ครบตามกรณีที่ระบุ ไม่ใช่การยืนยันทุกขนาด ทุกมุม ทุกข้อผิดพลาด หรือ Maxwell ของเสาทั้งแผ่นพร้อมกัน</p></html>'''
    (O/'สรุปการตรวจระบบ.html').write_text(html,encoding='utf-8')
    archive=B.parent/'Metasurface_n22_validation_20261024.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in O.iterdir():
            if p.is_file():z.write(p,arcname='system/'+p.name)
        for p in P.rglob('*.json'):z.write(p,arcname='physics/'+str(p.relative_to(P)))
        for p in P.rglob('ERROR.txt'):z.write(p,arcname='physics/'+str(p.relative_to(P)))
        for name in ['validate_n22_system.py','run_n22_physics_screen.py','report_n22_validation.py']:z.write(B/name,arcname='scripts/'+name)
    print(json.dumps(dict(system_checks=len(checks),geometry=geometry,physics_status=physics['status'],physics_cases=len(physics['entries']),archive=str(archive))))

if __name__=='__main__':main()
