import numpy as np
from wavefront_decoder import recover_phase, measure_shift

def main():
    assert np.max(abs(recover_phase(np.zeros((5,5)),np.zeros((5,5)),80.)))==0
    axis=np.arange(-4,5)*80.;x,y=np.meshgrid(axis,axis)
    truth=.002*x-.003*y+1e-5*(x*x+y*y)+3e-6*x*y
    recovered=recover_phase(.002+2e-5*x+3e-6*y,-.003+2e-5*y+3e-6*x,80.)
    assert np.sqrt(np.mean((recovered-(truth-truth.mean()))**2))<1e-8
    a=np.arange(-18,19)*1.67;xx,yy=np.meshgrid(a,a)
    def image(dx,dy):
        return np.exp(-((xx-dx-4)**2+(yy-dy)**2)/5)+.8*np.exp(-((xx-dx+4)**2+(yy-dy)**2)/7)
    result=measure_shift(image(0,0),image(2.3,-1.2),a,a)
    assert np.linalg.norm(np.array(result['shift_um'])-[2.3,-1.2])<.15,result
    assert not result['at_bound'],result
    def narrow(dx,dy):
        return np.exp(-((xx-dx-4)**2+(yy-dy)**2)/2)+np.exp(-((xx-dx+4)**2+(yy-dy)**2)/2)
    result=measure_shift(narrow(0,0),narrow(-2.45,3.2),a,a)
    assert np.linalg.norm(np.array(result['shift_um'])-[-2.45,3.2])<.15,result
    print('PASS: quadratic phase integration and independently sampled subpixel translation')
if __name__=='__main__':main()
