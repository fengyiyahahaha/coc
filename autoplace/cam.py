import numpy as np
from PIL import Image
PATCH=[(100,140,330,400),(960,120,1240,330)]
def gray(im): return np.asarray(im.convert('L').resize((1400,920),Image.BILINEAR),dtype=np.float32)
def edge(g):
    gx=np.zeros_like(g); gy=np.zeros_like(g); gx[:,1:-1]=g[:,2:]-g[:,:-2]; gy[1:-1]=g[2:]-g[:-2]; return np.hypot(gx,gy)
def shift(ref,cur,R=130,spots=None):
    out=[]
    for x0,y0,x1,y1 in spots or PATCH:
        a=ref[y0:y1,x0:x1]; X0,Y0=max(0,x0-R),max(0,y0-R); b=cur[Y0:min(919,y1+R),X0:min(1399,x1+R)]
        a0=a-a.mean(); H,Wd=b.shape
        F=np.fft.rfft2(b,(H,Wd)); T=np.conj(np.fft.rfft2(a0,(H,Wd))); c=np.fft.irfft2(F*T,(H,Wd))[:H-a.shape[0]+1,:Wd-a.shape[1]+1]
        S=np.cumsum(np.cumsum(np.pad(b,((1,0),(1,0))),0),1); S2=np.cumsum(np.cumsum(np.pad(b*b,((1,0),(1,0))),0),1); h,w=a.shape
        box=lambda I:I[h:,w:]-I[:-h,w:]-I[h:,:-w]+I[:-h,:-w]
        v=box(S2)-box(S)**2/(h*w); n=c/np.sqrt(np.maximum(v,1e-3)*(a0**2).sum())
        j,i=np.unravel_index(n.argmax(),n.shape); s=n[j,i]
        def sub(m,z,p): return 0 if p is None or z is None else 0.5*(m-p)/(m-2*s+p+1e-9)
        dj=sub(n[j-1,i],s,n[j+1,i]) if 0<j<n.shape[0]-1 else 0; di=sub(n[j,i-1],s,n[j,i+1]) if 0<i<n.shape[1]-1 else 0
        out.append((2*(i+di+X0-x0),2*(j+dj+Y0-y0),float(s)))
    return out
