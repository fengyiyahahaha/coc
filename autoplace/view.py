import os, time, sys
import numpy as np
from PIL import Image
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
from cam import edge, gray, shift
from coc_vision.geometry.tilelock import fixed_view, lock_to_tiles, to_fixed_view
HERE=os.path.dirname(os.path.abspath(__file__))
SCENES=os.path.join(os.environ.get('COC_RUN') or os.path.join(HERE,'run'),'scenes')
def load_refs():
    import glob, json; out=[]
    for f in sorted(glob.glob(os.path.join(HERE,'refs','*.png')))+sorted(glob.glob(os.path.join(SCENES,'*.png')),reverse=True):
        try: z=json.load(open(f[:-4]+'.json')); out.append((os.path.basename(f)[:-4],z['a'],tuple(z['o']),Image.open(f).convert('L').resize((1400,920),Image.BILINEAR)))
        except (OSError,ValueError,KeyError,TypeError) as e:
            if os.path.dirname(f)!=SCENES: raise
            print('  记住的场景读不了，跳过',os.path.basename(f),type(e).__name__,flush=True)
    return out
REFS=load_refs()
fresh=None
NEW,MOST='这一回新认的',12
def begin():
    global fresh; fresh=None; REFS[:]=[r for r in REFS if r[0]!=NEW]
def found():
    global fresh; begin(); im=now['im'].convert('L').resize((1400,920),Image.BILINEAR); fresh=im,now['a'],tuple(map(float,now['o'])); REFS.append((NEW,now['a'],fresh[2],im))
def remember():
    global fresh
    if fresh is None: return
    import glob, json; im,a,o=fresh; n=f'{time.time_ns()//10**6}'; at=os.path.join(SCENES,n)
    try:
        os.makedirs(SCENES,exist_ok=True); open(at+'.json','w').write(json.dumps({'a':a,'o':list(o)})); im.save(at+'.part','PNG'); os.replace(at+'.part',at+'.png')
        for f in sorted(glob.glob(os.path.join(SCENES,'*.png')))[:-MOST]: [os.remove(q) for q in (f,f[:-4]+'.json') if os.path.exists(q)]
    except OSError as e: print('  场景没存下来',e,flush=True); return
    begin(); REFS.append((n,a,o,im)); print('  记住了这个场景',n,flush=True)
def learned():
    return bool(now.get('who')) and os.path.exists(os.path.join(SCENES,now['who']+'.png'))
def forget():
    if now.get('who')==NEW: begin(); print('  这一回认的位置偏了，作废',flush=True); return True
    if not learned(): return False
    n=now['who']
    for e in ('.png','.json'): os.remove(os.path.join(SCENES,n+e))
    REFS[:]=[r for r in REFS if r[0]!=n]; print('  记住的场景认错了，作废',n,flush=True); return True
SPOTS=[(100,140,330,400),(960,120,1240,330)]
CORNERS=[(110,95,330,190),(980,60,1230,180),(110,560,330,740),(1000,560,1230,740)]
SPOTS_MENU=[(100,140,330,400),(130,520,430,740)]
class Lost(Exception): pass
class PanLimit(Lost):
    """Repeated, registered pans stopped at the same camera position."""
now={}

def _ncc(b,t):
    a=t-t.mean(); H,Wd=b.shape; h,w=a.shape
    c=np.fft.irfft2(np.fft.rfft2(b)*np.conj(np.fft.rfft2(a,(H,Wd))),(H,Wd))[:H-h+1,:Wd-w+1]
    S=np.cumsum(np.cumsum(np.pad(b.astype(np.float64),((1,0),(1,0))),0),1); S2=np.cumsum(np.cumsum(np.pad(b.astype(np.float64)**2,((1,0),(1,0))),0),1)
    box=lambda I:I[h:,w:]-I[:-h,w:]-I[h:,:-w]+I[:-h,:-w]
    v=box(S2)-box(S)**2/(h*w); n=c/np.sqrt(np.maximum(v,1)*(a**2).sum()); j,i=np.unravel_index(n.argmax(),n.shape); return float(n[j,i]),i,j
def _calibrate(im,REF,REF_A,REF_O,spots=SPOTS,span=.12):
    half=gray(im); best=None
    def scan(d,fs):
        nonlocal best
        g=half if d==1 else np.asarray(Image.fromarray(half).resize((1400//d,920//d),Image.BILINEAR)); cur=edge(g).copy(); cur[760//d:]=0; best=None
        for f in fs:
            r=edge(np.asarray(REF.resize((round(1400*f/d),round(920*f/d)),Image.BILINEAR),dtype=np.float32)); hits=[]
            for x0,y0,x1,y1 in spots:
                q=[round(k*f/d) for k in (x0,y0,x1,y1)]; s,i,j=_ncc(cur,r[q[1]:q[3],q[0]:q[2]]); hits.append((s,2*d*(i-q[0]),2*d*(j-q[1])))
            err=abs(hits[0][1]-hits[1][1])+abs(hits[0][2]-hits[1][2]); s=min(h[0] for h in hits)
            if err<14*d and (best is None or s>best[0]): best=(s,f,(hits[0][1]+hits[1][1])/2,(hits[0][2]+hits[1][2])/2)
    scan(4,np.arange(1-span,1+span+.001,0.02))
    if best: scan(2,best[1]+np.arange(-0.02,0.021,0.01))
    if best is None or best[0]<0.45: raise Lost(f'认不出镜头 {best}')
    s,f,dx,dy=best; a=REF_A*f; guess=(REF_O[0]*f+dx,REF_O[1]*f+dy); c=guess[1]+33*a; out=None; small=im.resize((1400,920),Image.BILINEAR) if im.width!=1400 else im
    for k in (a,a-0.3,a+0.3,a-0.6,a+0.6):
        try: r=lock_to_tiles(small,fixed_view(guess[0]/2,(c-33*k)/2,k/2),'checker')
        except Exception: continue
        if out is None or r.residual<out.residual: out=r
        if out.residual<0.03: break
    if out is None: raise Lost('地砖看不清')
    print(f'  锁地砖：残差 {out.residual:.3f}',flush=True)
    ox,oy,a2=(2*q for q in to_fixed_view(out.projection))
    if out.residual>0.06 or abs(ox-guess[0])>14 or abs(oy+33*a2-c)>12: raise Lost(f'地砖对不上 {out.residual:.3f} {guess,a} {ox,oy,a2}')
    now.update(ref=edge(gray(im)),o=(ox,oy),a=a2); return fixed_view(ox,oy,a2)
def calibrate(im,spots=SPOTS):
    err=None
    for span in (.12,.2):
        for n,a,o,r in REFS:
            try: G=_calibrate(im,r,a,o,spots,span); now['who']=n; return G
            except Lost as e: err=e
    raise Lost(f'没见过的场景 {err}')
def grid(im,R=130,corners=True):
    g=edge(gray(im)); s=shift(now['ref'],g,R)
    lo,hi=sorted(k[2] for k in s)
    if (lo<0.6 and hi<0.7) or abs(s[0][0]-s[1][0])>3 or abs(s[0][1]-s[1][1])>3:
        c=[k for k in s+(shift(now['ref'],g,R,CORNERS) if corners else []) if k[2]>=0.6]; b=max(c,key=lambda k:k[2],default=(0,0,0)); c=[k for k in c if abs(k[0]-b[0])<=3 and abs(k[1]-b[1])<=3]
        if b[2]<0.75 or len(c)<2: raise Lost(f'镜头变了或被挡住：{s}')
        s=c
    return fixed_view(now['o'][0]+sum(k[0] for k in s)/len(s),now['o'][1]+sum(k[1] for k in s)/len(s),now['a'])
def verdict(s,d):
    near=lambda a,b: abs(a[0]-b[0])+abs(a[1]-b[1])<=3
    clear=[k for k in s if k[2]>=.6]; best=max(s,key=lambda k:k[2])
    if best[2]>=.75 and all(near(k,d) for k in clear): return True
    if best[2]>=.7 or len(clear)>1:
        same=[k for k in s if near(k,best)]
        if len(same)>1 and all(near(k,best) for k in clear): return near(best,d)
    return None
def stayed(im,G):
    g=edge(gray(im)); at=G.tile_to_pixel(0,0); d=float(at[0])-now['o'][0],float(at[1])-now['o'][1]; r=verdict(shift(now['ref'],g),d)
    return verdict(shift(now['ref'],g,spots=CORNERS),d) if r is None else r
def zoom_out(p):
    p.pinch(1400,1000,800,180); time.sleep(0.8); return calibrate(p.shot())
def adopt(im,ox,oy,a):
    now.update(ref=edge(gray(im)),im=im,o=(ox,oy),a=a); return fixed_view(ox,oy,a)
def whole(im,o,a):
    G=adopt(im,o[0],o[1],a)
    try: r=lock_to_tiles(im,fixed_view(o[0]/2,o[1]/2,a/2),'checker'); ox,oy,a2=(2*q for q in to_fixed_view(r.projection))
    except Exception as e: print('  拼好的图没锁上地砖',str(e)[:80],flush=True); return G
    print(f'  拼好的图锁地砖：残差 {r.residual:.3f}，差 {ox-o[0]:.1f},{oy-o[1]:.1f}',flush=True)
    if r.residual>0.06: return G
    if abs(ox-o[0])>6 or abs(oy-o[1])>6 or abs(a2-a)>.15: raise Lost(f'上下两屏拼歪了 {ox-o[0]:.1f},{oy-o[1]:.1f}')
    return adopt(im,ox,oy,a2)
TOP,LOW=40,1512
def seen_all():
    lo,hi=now.get('rows',(0,88)); y,t=now['o'][1],0.75*now['a']; return 66*now['a']<=1315 or y+t*(lo-1)>=TOP-4 and y+t*(hi+1.3)<=LOW+4
NEAR=160
def near(p,G):
    lost=0.0
    for _ in range(4):
        x,y=now['o']; a=now['a']; d=760-44*0.75*a-y
        if not p.far and 66*a<=1315 or abs(d)<=NEAR: return G
        print(f'  认出来的地图离正中 {d:.0f}，不信，拖回正中重认',flush=True); from place import deselect; p.middle((x,y),a,d+lost); time.sleep(0.5); deselect(p); G=calibrate(p.half()); lost+=760-44*0.75*now['a']-now['o'][1]
    raise Lost('地图拖不回正中')
def pull(p,G):
    lost=0.0
    for _ in range(4):
        if not p.far: break
        x,y=now['o']; a=now['a']; mid=y+44*0.75*a; low=p.lowest()-(42+20+3+2*1.12-44)*0.75*a
        to=low-30 if mid>low-8 else min(760,low-30) if mid<760-1.5*a else None
        if to is None or abs(to-mid) < 2: break
        from place import deselect; d=to-mid; print(f'  地图停得偏，竖着挪 {d:.0f}',flush=True); was=p.b.eye; p.middle((x,y),a,d+lost); time.sleep(0.5); deselect(p); h=p.half(); k=p.b.went((x,y),a,was,p.b.eye,420)
        if k is None: raise Lost('挪了地图以后认不出挪到哪了')
        G=adopt(h,x+k[0],y+k[1],a); lost+=to-(now['o'][1]+44*0.75*a)
    return G
def center(p,G):
    if p.far: h=p.half(); G=grid(h,corners=False); now['o']=tuple(map(float,G.tile_to_pixel(0,0))); now['ref']=edge(gray(h)); now['im']=h; return pull(p,G)
    y,a=now['o'][1],now['a']; d=760-44*0.75*a-y; lo,hi=now.get('rows',(0,88)); big=66*a>1315
    if big: d=(TOP+LOW)/2-0.75*a*(lo+hi)/2-y
    if not (100<y<1415-66*a) and not (big and seen_all()):
        y=900 if not big else 1470 if d<0 else 150
        p.drag([(2230,y),(2230,y+d)],step=16,settle=300,why='地图挪到正中'); time.sleep(0.35)
        from place import deselect; deselect(p)
        h=p.half(); R=420 if big else 130
        for _ in range(4):
            G=grid(h,R); k=p.half(); G2=grid(k,R); a,b=G.tile_to_pixel(0,0),G2.tile_to_pixel(0,0); h,G=k,G2
            if abs(float(a[0]-b[0]))+abs(float(a[1]-b[1]))<1: break
    else: h=p.half(); G=grid(h)
    now['o']=tuple(map(float,G.tile_to_pixel(0,0))); now['ref']=edge(gray(h)); now['im']=h; return G
def nudge(du,dv):
    G=fixed_view(*now['o'],now['a']); x,y=G.tile_to_pixel(du,dv); now['o']=(float(x),float(y)); return fixed_view(*now['o'],now['a'])
