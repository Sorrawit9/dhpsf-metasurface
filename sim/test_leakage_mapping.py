import numpy as np
from map_dual_mask import choose

def check():
    from leakage_mapping import choose_penalized
    rng=np.random.default_rng(42);pl,pr=rng.uniform(-np.pi,np.pi,(2,9));c=np.array([.7*np.exp(.2j),.9*np.exp(1j),.8*np.exp(-.7j)]);a=np.array([.4j,.2,.3])
    old=choose(pl,pr,c);zero=choose_penalized(pl,pr,c,a,0)
    assert np.array_equal(old[0],zero[0]) and np.allclose(old[1],zero[1])
    angles=np.linspace(-np.pi/2,np.pi/2,20001)
    for weight in [.5,1,2]:
        ids,t=choose_penalized(pl,pr,c,a,weight)
        for k in range(len(pl)):
            actual=abs(c[ids[k]]*np.exp(2j*t[k])-np.exp(1j*pl[k]))**2+abs(c[ids[k]]*np.exp(-2j*t[k])-np.exp(1j*pr[k]))**2+weight*abs(a[ids[k]])**2
            brute=min(np.min(abs(cc*np.exp(2j*angles)-np.exp(1j*pl[k]))**2+abs(cc*np.exp(-2j*angles)-np.exp(1j*pr[k]))**2+weight*abs(aa)**2) for cc,aa in zip(c,a))
            assert actual<=brute+1e-8
    print('PASS: zero-weight reproduces baseline; penalized joint-channel choice matches independent angle-grid search')

if __name__=='__main__':check()
