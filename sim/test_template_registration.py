"""Independent analytic non-Gaussian image and pixel integration controls."""
import numpy as np

def analytic(x,y):
    # Unequal elongated main lobes plus weak asymmetric side features.
    return (np.exp(-.5*((x+.1)**2/2.5**2+(y-4)**2/1.2**2))+
            .87*np.exp(-.5*((x-.15)**2/2.2**2+(y+4)**2/1.4**2))+
            .09*np.exp(-.5*((x-5)**2/1.1**2+(y-1.5)**2/1.5**2))+
            .05*np.exp(-.5*((x+3.5)**2/1.3**2+(y+8)**2/1.1**2)))

def check(tolerance=1e-9):
    from psf_template_registration import register_template
    axis=(np.arange(116)-57.5)*.35;X,Y=np.meshgrid(axis,axis);template=analytic(X,Y)
    nodes,weights=np.polynomial.legendre.leggauss(8)
    worst=0;count=0
    for offset in [0,.61]:
        cam=(np.arange(18)-8.5)*1.67+offset;CX,CY=np.meshgrid(cam,cam)
        for angle,sx,sy in [(0,0,0),(-2.3,.31,-.22),(1.7,-.24,.38)]:
            th=np.deg2rad(angle);I=np.zeros_like(CX)
            for i,u in enumerate(nodes):
                for j,v in enumerate(nodes):
                    xx=CX+u*.835-sx;yy=CY+v*.835-sy
                    I+=weights[i]*weights[j]/4*analytic(np.cos(th)*xx+np.sin(th)*yy,-np.sin(th)*xx+np.cos(th)*yy)
            r=register_template(template,axis,axis,I,cam,cam,tolerance=tolerance)
            err=abs(r['rotation_deg']-angle);worst=max(worst,err);count+=1
            assert r['converged'] and err<.15,(angle,r)
            assert abs(r['shift_x_um']-sx)<.04 and abs(r['shift_y_um']-sy)<.04,r
    print(f'PASS {count} independently integrated non-Gaussian controls; max angle error {worst:.4f} deg')
    return dict(cases=count,max_angle_error_deg=worst)

if __name__=='__main__':check()
