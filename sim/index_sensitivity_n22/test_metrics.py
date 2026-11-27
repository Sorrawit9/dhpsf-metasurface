import json
from pathlib import Path
import numpy as np
from validate_n22_index_sensitivity import metrics

x=np.linspace(-5,5,7)
xx, yy=np.meshgrid(x,x)
truth=xx**2+yy**2
truth-=truth.mean()
out=metrics(truth,truth*1.25,np.ones_like(truth),np.zeros_like(truth))
assert abs(out['gain']-1.25)<1e-12
assert out['opd_rmse_nm']>0
assert out['shape_rmse_nm']<1e-10
assert metrics(np.zeros_like(truth),truth,truth,truth)['gain'] is None
