import numpy as np
from material_index_sweep import replace_pillar_index

def main():
    original=np.array([1.,1/1.46**2,.25,.25],np.float32)
    for n in [2.,2.1,2.2]:
        changed=replace_pillar_index(original,n)
        assert np.array_equal(changed[:2],original[:2])
        assert np.allclose(changed[2:],1/n**2)
        assert np.array_equal(original,np.array([1.,1/1.46**2,.25,.25],np.float32))
    try:replace_pillar_index(np.ones(4),2.2)
    except ValueError:pass
    else:raise AssertionError('Missing pillar mask must be detected')
    print('PASS: only pillar material changes; air, glass, shape and input preserved')
if __name__=='__main__':main()
