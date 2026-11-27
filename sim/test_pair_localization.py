"""Analytic pixel-integrated pairs: test camera phase and small genuine tilt."""
import numpy as np
from scipy.special import erf
from paper_compare_actual import measure

def synthetic(cx=40,tilt=.4):
    axis=(np.arange(1024)-511.5)*1.67
    x=axis[abs(axis-cx)<15]-cx;X,Y=np.meshgrid(x,x)
    def G(a,c,s):return .5*(erf((a+.835-c)/(s*np.sqrt(2)))-erf((a-.835-c)/(s*np.sqrt(2))))
    I=G(X,-tilt/2,2.4)*G(Y,4,1.3)+G(X,tilt/2,2.4)*G(Y,-4,1.3)
    expected=np.degrees(np.arctan2(8,-tilt))%180
    return I,x,expected

def check(localize):
    for cx in [39.5,40,40.5,41]:
        for tilt in [0,.4,-.4]:
            I,x,expected=synthetic(cx,tilt);m=localize(I,x,x)
            err=abs((m['angle_deg']-expected+90)%180-90)
            assert err<.25,(cx,tilt,m['angle_deg'],expected,err)
    print('PASS analytic integrated double spots: 12 subpixel phases/tilts, angle error <0.25 deg')

if __name__=='__main__':
    check(measure)
