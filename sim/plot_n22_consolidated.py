from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(r'C:\Users\User\Downloads\dhpsf_research\unitcell_sim\library_n22_consolidated_20261018');d=json.loads((p/'library.json').read_text());es=d['entries']
fig,ax=plt.subplots(figsize=(10,5.5))
for r in es:
 x=r['phase_mod_pi_deg'];y=r['cross_power_mean']*100
 ax.scatter(x,y,s=80,color='#2078a6' if y>=70 else '#a9b5bd',edgecolor='white',zorder=3)
 ax.annotate(f"{r['width_nm']}x{r['length_nm']}",(x,y),xytext=(4,7 if r['width_nm']!=125 else -17),textcoords='offset points',fontsize=10)
c=d['coverage'];ax.axvspan(c['gap_start_deg'],c['gap_end_unwrapped_deg'],color='#ef9b39',alpha=.18,label=f"Largest gap above 70%: {c['largest_gap_mod_pi_deg']:.1f} deg")
ax.axhline(70,color='gray',ls='--',lw=1);ax.set(xlim=(0,180),ylim=(55,106),xlabel='Converted-field phase modulo 180 degrees',ylabel='Converted / incident power (%)',title='n = 2.2: consolidated time-screened trial library (9 geometries)');ax.grid(alpha=.2);ax.legend(loc='lower right');fig.text(.5,.015,'12.5 nm grid. Updated three cases use 6400 fs. Most entries still lack second-grid validation.',ha='center',fontsize=10);fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(p/'phase_coverage.png',dpi=180)
print(p/'phase_coverage.png')
