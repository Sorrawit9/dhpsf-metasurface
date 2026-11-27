from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
B=Path(__file__).parent;out=B/'patch_validation_2x2';cases=json.loads((out/'proposals.json').read_text())
fig,axes=plt.subplots(2,3,figsize=(10,7),layout='constrained')
for col,site in enumerate(['edge_left','edge_top','edge_right']):
    before=next(c for c in cases if c['site']==site and c['version']=='before')
    after=next(c for c in cases if c['site']==site and c['version']=='after')
    for row,case in enumerate([before,after]):
        ax=axes[row,col]
        for n,p in enumerate(case['pillars']):
            w,h=p['width_nm'],p['length_nm'];t=p['theta_rad'];R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
            corners=np.array([[-w/2,-h/2],[w/2,-h/2],[w/2,h/2],[-w/2,h/2]])@R.T+np.array([(p['cell_x']+.5)*350,(p['cell_y']+.5)*350])
            changed=(before['pillars'][n]['width_nm'],before['pillars'][n]['length_nm'])!=(after['pillars'][n]['width_nm'],after['pillars'][n]['length_nm'])
            color='#ed7543' if row==1 and changed else '#164478'
            ax.add_patch(Polygon(corners,facecolor=color))
        ax.axvline(350,color='#aab3bc',lw=.8);ax.axhline(350,color='#aab3bc',lw=.8)
        ax.set(xlim=(0,700),ylim=(0,700),aspect='equal',xlabel='x (nm)',ylabel='y (nm)',title=f"{site.replace('_',' ').title()} / {'Before' if row==0 else 'After'}")
fig.suptitle('Four-pillar simulation patches: top view\nOrange = repaired pillar; 700 x 700 nm patch repeats periodically')
fig.savefig(out/'patch_geometry.png',dpi=160)
