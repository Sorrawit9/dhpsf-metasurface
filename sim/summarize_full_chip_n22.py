"""Inspect saved full-chip results; produce Thai review page and portable archive."""
from pathlib import Path
import json,base64,zipfile,csv
import numpy as np
B=Path(__file__).parent;O=B/'full_chip_n22_dx125_20261024'
r=json.loads((O/'results.json').read_text());m=json.loads((O/'layout_manifest.json').read_text())
lib=json.loads((O/'library.json').read_text())['entries'];v=json.loads((O/'verification.json').read_text())
assert len(r['probes'])==9 and sum(m['shape_counts'])==m['nanopillar_sites']
assert all(v['protected_files_unchanged'].values())
with np.load(O/'pillar_layout.npz') as g:
    assert g['library_id'].shape==(4114,4114)
    assert g['library_id'].max()<12 and np.isfinite(g['rotation_rad']).all()
    counts=np.bincount(g['library_id'].ravel(),minlength=12)
    assert counts.tolist()==m['shape_counts']
U=np.array([[1,1],[1j,-1j]])/np.sqrt(2)
J=np.array([np.array(e['jones_real'])+1j*np.array(e['jones_imag']) for e in lib]);C=U.conj().T@J@U
cross=float(np.sum(counts*.5*(abs(C[:,1,0])**2+abs(C[:,0,1])**2))/counts.sum())
leak=float(np.sum(counts*.5*(abs(C[:,0,0])**2+abs(C[:,1,1])**2))/counts.sum())
checks=[]
for a in [0,1,9.4]:
    with np.load(O/f'camera_tilt_{a:g}.npz') as g:
        for ch in ['LCP','RCP','LP']:
            I=g[ch];assert I.shape==(1024,1024) and np.isfinite(I).all() and I.min()>=0
            p=next(x for x in r['probes'] if x['tilt_x_deg']==a and x['input']==ch)
            fraction=float(I.sum(dtype=np.float64)/(m['nanopillar_sites']*.35**2))
            assert abs(fraction-p['camera_window_fraction_of_incident'])<1e-10
            checks.append(dict(angle_deg=a,input=ch,recomputed_camera_fraction=fraction))
metrics=dict(cross_conversion_incident_fraction=cross,co_leakage_incident_fraction=leak,selected_shapes=int(np.count_nonzero(counts)),saved_camera_rechecks=checks)
(O/'independent_saved_verification.json').write_text(json.dumps(metrics,indent=2))
with (O/'shape_usage.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['library_id','width_nm','length_nm','number_of_posts','fraction'])
    for i,(e,c) in enumerate(zip(lib,counts)):w.writerow([i,e['width_nm'],e['length_nm'],int(c),float(c/counts.sum())])
rows=''.join(f"<tr><td>{p['tilt_x_deg']:g}°</td><td>{p['input']}</td><td>{100*p['scalar_output_norm_fraction']:.2f}%</td><td>{100*p['camera_window_fraction_of_incident']:.2f}%</td></tr>" for p in r['probes'])
def img(name):
    return '<img src="data:image/png;base64,'+base64.b64encode((O/name).read_bytes()).decode()+'">'
text=f'''<!doctype html><html lang="th"><meta charset="utf-8"><title>ผลจำลองทั้งแผ่น n=2.2</title>
<style>body{{font-family:"Leelawadee UI",sans-serif;max-width:1100px;margin:40px auto;line-height:1.8;color:#183044;padding:20px}}h1,h2{{color:#07536b}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccd9df;padding:8px}}.note{{background:#fff0d1;padding:20px}}.metric{{background:#e6f5f5;padding:20px}}</style>
<h1>ผลจำลอง metasurface ทั้งแผ่น — n=2.2</h1>
<p>ใช้ผลเสา FDTD mesh 12.5 nm เดิม → เลือกขนาดและมุมเสาทุกตำแหน่ง → Full Jones → Angular Spectrum ระยะ 470 µm → รวมลงพิกเซลกล้อง 1.67 µm</p>
<div class="metric">แผ่นกว้าง {m['width_um']:.1f} µm ≈ 1.44 mm · {m['nanopillar_sites']:,} ตำแหน่ง · library 12 ขนาด (แบบนี้เลือกใช้จริง {metrics['selected_shapes']} ขนาด) · ความยาวคลื่น 532 nm<br>
เฟสคลาด RMS ≈ {m['phase_rms_deg'][0]:.2f}° · แสงเปลี่ยนขั้วเฉลี่ย {100*cross:.2f}% · แสงรั่วขั้วเดิม {100*leak:.2f}% เทียบกำลังแสงขาเข้า</div>
<h2>1. เสาทั้งแผ่นจัดอย่างไร</h2><p>ซ้าย: ขนาดเสาที่เลือก กลาง: มุมหมุน ขวา: เฟสเป้าหมาย LCP ภาพลดความละเอียดเพื่อแสดงผล แต่ไฟล์ layout เก็บครบทุกตำแหน่ง</p>{img('whole_chip_layout.png')}
<h2>2. กล้องจะเห็นอะไร</h2><p>แถวบนเป็นทั้งหน้าต่างกล้อง แถวล่างขยายกลางภาพ ทั้งสามคอลัมน์ใส่ phase ramp จำลองมุมเอียงต่างกัน โดยยังใช้การตอบสนองของเสาที่แสงตกตั้งฉาก</p>{img('whole_chip_camera.png')}
<h2>3. เทียบกับชุดเดิม</h2><p>แถวบน n=2.0 เดิม แถวล่าง n=2.2 ใหม่ แต่ละภาพปรับความสว่างด้วยค่าสูงสุดของตัวเอง จึงใช้ดูรูปร่าง ไม่ใช้ตัดสินประสิทธิภาพจากความสว่าง ทั้ง library และวิธีเก็บ Jones ต่างกัน จึงไม่ใช่การเปลี่ยน n อย่างเดียว</p>{img('old_new_camera.png')}
<h2>4. กำลังแสงที่วัดได้</h2><table><tr><th>มุมเอียงจำลอง</th><th>แสงเข้า</th><th>กำลังบนระนาบออก / แสงเข้า</th><th>กล้องเก็บได้ / แสงเข้า</th></tr>{rows}</table>
<p>กำลังที่กล้องเก็บได้รวมแสงรั่วและแสงนอกคู่จุดด้วย จึงไม่ใช่ focusing efficiency</p>
<h2>5. ตรวจอะไรแล้ว</h2><p>ตรวจสูตรเลือกเสาเทียบการไล่มุมโดยตรง 19 กรณี ตรวจหมุน Jones matrix ตรวจพลังงานไม่เพิ่มระหว่างการเดินทาง ตรวจค่ากล้องจากไฟล์ที่บันทึกครบ 9 ภาพ และตรวจว่าไฟล์ production เดิมไม่เปลี่ยน</p>
<div class="note"><b>ขอบเขตของผล:</b> เป็น optical model ทั้งแผ่น ไม่ใช่ Maxwell ของเสา 16.9 ล้านต้นพร้อมกัน แผนผังสร้างใหม่ตามสมมติฐานเดิม ไม่ใช่ GDS ต้นฉบับ ใช้สูตรหมุนเสาและ local periodic approximation การตรวจ mesh ของเสาหมุนยังไม่ครบ ยังไม่ยืนยันเพื่อนบ้านทั้งชิป การตอบสนองเสาต่อแสงเอียง detector noise หรือ decoder จึงไม่ใช่หลักฐานยืนยัน dynamic range ±9.4° หรือความพร้อมผลิตจริง</div>
<p>ไฟล์สำคัญ: pillar_layout.npz (ทุกตำแหน่ง), library.json (ขนาดและ Jones), camera_tilt_*.npz (ข้อมูลกล้อง), results.json, verification.json, independent_saved_verification.json, shape_usage.csv</p></html>'''
(O/'สรุปผลทั้งแผ่น.html').write_text(text,encoding='utf-8')
archive=B.parent/'Metasurface_n22_full_chip_20261024.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in O.iterdir():
        if p.is_file():z.write(p,arcname=p.name)
    for name in ['sim_full_chip_n22.py','summarize_full_chip_n22.py','FULL_CHIP_N22_PLAN.md']:z.write(B/name,arcname='scripts/'+name)
print(json.dumps(dict(metrics=metrics,archive=str(archive),elapsed_seconds=r['elapsed_seconds'])))
