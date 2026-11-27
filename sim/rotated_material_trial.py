"""Rasterized rotated rectangles, then Yee material assignment on their voxel faces.
This is a staircase approximation, NOT a conformal treatment of an oblique interface.
"""
import numpy as np
from yee_material import staggered_inverse_permittivity

def rotated_mask(shape,grid_nm,width_nm,length_nm,angle_deg):
 nx,ny=shape;t=float(angle_deg)%180
 if np.isclose(t,0,atol=1e-10) or np.isclose(t,90,atol=1e-10):
  w,l=(width_nm,length_nm) if np.isclose(t,0,atol=1e-10) else (length_nm,width_nm)
  wx,ly=round(w/grid_nm),round(l/grid_nm);m=np.zeros(shape,bool)
  m[(nx-wx)//2:(nx-wx)//2+wx,(ny-ly)//2:(ny-ly)//2+ly]=True
  return m
 x=(np.arange(nx)+.5)*grid_nm-nx*grid_nm/2;y=(np.arange(ny)+.5)*grid_nm-ny*grid_nm/2
 xx,yy=np.meshgrid(x,y,indexing='ij');a=np.deg2rad(t)
 u=xx*np.cos(a)+yy*np.sin(a);v=-xx*np.sin(a)+yy*np.cos(a)
 return (u>=-width_nm/2-1e-10)&(u<width_nm/2-1e-10)&(v>=-length_nm/2-1e-10)&(v<length_nm/2-1e-10)

def make_rotated_material(bare_inverse,grid_nm,width_nm,length_nm,angle_deg,n=2.2):
 a=np.asarray(bare_inverse).copy();assert a.shape[0]==1
 mask=rotated_mask(a.shape[1:3],grid_nm,width_nm,length_nm,angle_deg)
 z0=round(1100/grid_nm);z1=round(2100/grid_nm)
 slab=a[0,:,:,z0:z1];slab[mask]=1/n**2
 area=float(mask.sum()*grid_nm**2)
 meta=dict(angle_deg=angle_deg,requested_area_nm2=width_nm*length_nm,raster_area_nm2=area,relative_area_error=area/(width_nm*length_nm)-1,
  material_method='Binary staircase voxels followed by electric-component dual-cell average. Not oblique-interface conformal subpixel averaging.')
 return staggered_inverse_permittivity(a),mask,meta

def rotate_jones(J,angle_deg):
 t=np.deg2rad(angle_deg);R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
 return R@np.asarray(J)@R.T
