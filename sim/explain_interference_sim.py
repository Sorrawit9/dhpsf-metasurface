"""Beginner figures from saved numerical data; no new FDTD."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from evaluate_n22_trial_lens import scalar_field
from sim_wavefront_recovery import crop
from wavefront_decoder import measure_shift
B=Path(__file__).parent;O=B/'explain_interference_20261024';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['Leelawadee UI','DejaVu Sans'],'font.size':13})
entries=[e for p in ['library_n22_consolidated_20261018/library.json','library_n22_gapfill_20261018/results.json'] for e in json.loads((B/p).read_text())['entries'] if e['accepted_for_trial']]
U=np.array([[1,1],[1j,-1j]])/np.sqrt(2);J=np.array([np.array(e['jones_real'])+1j*np.array(e['jones_imag']) for e in entries]);C=U.conj().T@J@U
with np.load(B/'fast_trial_dx125_20261023/expanded12_layout.npz') as g:ids=g['library_id'];t=g['rotation_rad'];mask=g['aperture'];x=g['x_m'];y=g['y_m']
p=np.zeros(mask.shape,complex);p[mask]=C[ids,1,0]*np.exp(2j*t)
X,Y=np.meshgrid(x,y);quad=np.exp(1j*np.pi*(X*X+Y*Y)/(532e-9*470e-6));I=scalar_field(p,quad)
rng=np.random.default_rng(24);q=p.copy();q[mask]*=np.exp(1j*rng.uniform(-np.pi,np.pi,mask.sum()));random=scalar_field(q,quad)
axis=np.fft.fftshift(np.fft.fftfreq(2048,350e-9))*532e-9*470e-6*1e6;m=abs(axis)<18;v=axis[m]
fig,axs=plt.subplots(1,3,figsize=(13,4.7),layout='constrained')
axs[0].imshow(np.angle(p),origin='lower',cmap='twilight',extent=[x[0]*1e6,x[-1]*1e6,y[0]*1e6,y[-1]*1e6],vmin=-np.pi,vmax=np.pi);axs[0].set_title('1. เฟสจากเสาหลายต้น\nสี = จังหวะของคลื่น ไม่ใช่ความสว่าง')
for ax,data,title in [(axs[1],I,'2. รวมคลื่นพร้อมเฟสที่ออกแบบ\nแสงเสริมกันเป็นคู่จุด'),(axs[2],random,'3. ทดลองสุ่มเฟสให้ผิด\nกำลังแสงที่ออกจากเสาเท่าเดิม แต่คู่จุดหาย')]:
    ax.imshow(data[np.ix_(m,m)]/I.max(),origin='lower',extent=[v[0],v[-1]]*2,cmap='magma',norm=LogNorm(vmin=1e-5,vmax=1));ax.set_title(title)
for ax in axs:ax.set(xlabel='x (µm)',ylabel='y (µm)')
fig.suptitle('ผลคำนวณหนึ่งช่องรับแสง: รวมสนามก่อน แล้วหาความเข้ม |ΣE|² (สองภาพขวาใช้สเกล log เดียวกัน)',fontsize=18)
fig.savefig(O/'interference_pair.png',dpi=175);plt.close(fig)
assert np.isclose(I.sum(),random.sum(),rtol=1e-10)
S=B/'system_validation_n22_20261024';F=B/'full_chip_n22_dx125_20261024'
with np.load(F/'camera_tilt_0.npz') as g:ref=g['LP'];ca=g['camera_axis_um']
with np.load(S/'camera_defocus.npz') as g:probe=g['LP']
cx=cy=440.;A,xx,yy=crop(ref,ca,cx,cy);D,_,_=crop(probe,ca,cx,cy);fit=measure_shift(A.copy(),D.copy(),xx,yy)
fig,axs=plt.subplots(1,3,figsize=(13,4.8),layout='constrained')
ext=[xx[0],xx[-1],yy[0],yy[-1]]
for ax,im,title in [(axs[0],A,'1. ภาพอ้างอิง: หน้าคลื่นแบน'),(axs[1],D,'2. ใส่หน้าคลื่นโค้งที่รู้ค่า')]:
    ax.imshow(im/A.max(),origin='lower',extent=ext,cmap='magma',vmin=0,vmax=1);ax.set(title=title,xlabel='x จากศูนย์ช่องรับแสง (µm)',ylabel='y (µm)');ax.axvline(0,color='cyan',lw=.7,alpha=.6);ax.axhline(0,color='cyan',lw=.7,alpha=.6);ax.set_xlim(-20,20);ax.set_ylim(-20,20)
axs[1].text(.03,.97,f"คู่จุดเลื่อน x ≈ {fit['shift_um'][0]:.2f} µm\ny ≈ {fit['shift_um'][1]:.2f} µm",transform=axs[1].transAxes,va='top',color='white',fontsize=12,bbox={'facecolor':'black','alpha':.6,'edgecolor':'none'})
with np.load(S/'defocus_LP_LCP_0_0.npz') as g:
    a=g['axis_um'];j=np.argmin(abs(a));truth=g['input_phase_rad'][j]*532/(2*np.pi);recovered=g['recovered_phase_rad'][j]*532/(2*np.pi)
axs[2].plot(a,truth,label='ความโค้งที่ใส่',lw=2.5);axs[2].plot(a,recovered,'o--',label='อ่านกลับจากภาพ',ms=4);axs[2].set(title='3. รวมการเลื่อนจากหลายช่อง\nอ่านหน้าคลื่นกลับได้ใกล้ค่าที่ใส่',xlabel='ตำแหน่งบนแผ่น x (µm)',ylabel='ระยะทางแสงเทียบค่าเฉลี่ย (nm)');axs[2].grid(alpha=.2);axs[2].legend(fontsize=11)
fig.suptitle('ภาพกล้องจริงจากข้อมูล sim ทั้งแผ่น: ใช้ภาพอ้างอิงที่เก็บไว้ ไม่ต้องมีลำแสงอ้างอิงอีกลำ',fontsize=16)
fig.savefig(O/'camera_to_curvature.png',dpi=175);plt.close(fig)
(O/'PROVENANCE.json').write_text(json.dumps(dict(interference='Saved 12-shape single-aperture pupil; scalar Fresnel calculation. Randomized phase is a new numerical control, not FDTD.',camera='Saved whole-chip LP images, flat and defocus; camera pixel 1.67 um. Known-layout reference calibration.',selected_LCP_window_um=[cx,cy],fitted_shift_um=fit['shift_um'],equal_pupil_energy_verified=True),indent=2))
print(json.dumps(dict(output=str(O),shift_um=fit['shift_um'])))

