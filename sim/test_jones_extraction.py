import numpy as np

def check():
    from analyse_leakage_search import jones_from_ratios
    for tx,ty,bare in [(1,-1,1),(1,1,1),(.8+.2j,-.3+.7j,.964)]:
        c,a=jones_from_ratios(tx,ty,bare)
        assert np.isclose(abs(c)**2+abs(a)**2,bare*(abs(tx)**2+abs(ty)**2)/2)
        assert np.allclose([a+c,a-c],np.sqrt(bare)*np.array([tx,ty]))
    c,a=jones_from_ratios(np.exp(.31j),-np.exp(.31j),1)
    assert abs(a)<1e-12 and np.isclose(abs(c)**2,1)
    print('PASS Jones eigenvalue reconstruction, half-wave limit and circular power identity')

if __name__=='__main__':check()
