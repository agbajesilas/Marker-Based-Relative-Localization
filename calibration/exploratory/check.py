import sys,cv2,numpy as np,copy
sys.path.insert(0,'.'); sys.path.insert(0,sys.argv[0].rsplit('/',1)[0])
from r3d_io import R3DReader
from scalefit import fit
path=sys.argv[1]; step=int(sys.argv[2]); full=len(sys.argv)>3
rd=R3DReader(path); pf=np.array(rd.meta['perFrameIntrinsicCoeffs'])
d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
b=cv2.aruco.CharucoBoard((7,5),0.035,0.026,d); det=cv2.aruco.CharucoDetector(b)
V=[];tried=0
for j in range(0,len(rd.frame_ids),step):
    g=cv2.cvtColor(rd.rgb(rd.frame_ids[j]),cv2.COLOR_BGR2GRAY); tried+=1
    cc,ci,_,_=det.detectBoard(g)
    if ci is None or len(ci)<12: continue
    o,p=b.matchImagePoints(cc,ci); p=p.reshape(-1,2)
    x0,y0=np.maximum(p.min(0).astype(int),0); x1,y1=p.max(0).astype(int)
    roi=g[y0:y1+1,x0:x1+1].astype(np.float64)
    # edge sharpness: mean of top-5% gradient magnitude / local contrast (scale-free-ish)
    gx=cv2.Sobel(roi,cv2.CV_64F,1,0); gy=cv2.Sobel(roi,cv2.CV_64F,0,1); gm=np.hypot(gx,gy)
    con=np.percentile(roi,95)-np.percentile(roi,5)+1e-6
    V.append(dict(fa=pf[j,0],obj=o.reshape(-1,3),pts=p,n=len(ci),w=x1-x0,es=np.percentile(gm,99)/con))
n=np.array([v['n'] for v in V]); w=np.array([v['w'] for v in V]); es=np.array([v['es'] for v in V])
print(f'{path.split("/")[-1]}: sampled {tried}, usable {len(V)} ({100*len(V)/tried:.0f}%), all-24 {(n==24).sum()}')
for lo,hi in ((80,160),(160,260),(260,600)):
    m=(w>=lo)&(w<hi)
    if m.sum(): print(f'   edge sharpness, board {lo}-{hi}px wide: {np.median(es[m]):.2f}  (n={m.sum()})')
if not full: sys.exit()
K0=np.array([[680,0,362.5],[0,680,484.2],[0,0,1.]]); ang=[];z=[];tx=[];ty=[]
for v in V:
    _,r,t=cv2.solvePnP(v['obj'],v['pts'],K0,None); R,_=cv2.Rodrigues(r)
    nrm=R[:,2]; ang.append(np.degrees(np.arccos(abs(nrm[2])))); z.append(t[2,0])
    tx.append(np.degrees(np.arctan2(nrm[0],abs(nrm[2])))); ty.append(np.degrees(np.arctan2(nrm[1],abs(nrm[2]))))
ang=np.array(ang); print('tilt deg pct10/50/90/max', np.percentile(ang,[10,50,90,100]).round(), ' left/right range %.0f..%.0f, up/down %.0f..%.0f'%(min(tx),max(tx),min(ty),max(ty)))
print('distance m %.2f-%.2f (median %.2f)'%(min(z),max(z),np.median(z)))
H=np.zeros((4,3),int)
for v in V:
    for x,y in v['pts']: H[min(3,int(y/240)),min(2,int(x/240))]+=1
print('coverage (top..bottom x left..right), % of views with a corner in cell:')
C=np.zeros((4,3))
for v in V:
    c=np.zeros((4,3),bool)
    for x,y in v['pts']: c[min(3,int(y/240)),min(2,int(x/240))]=True
    C+=c
print((100*C/len(V)).round())
P=np.vstack([v['pts'] for v in V]); print('corner extent x %.0f-%.0f /720, y %.0f-%.0f /960'%(P[:,0].min(),P[:,0].max(),P[:,1].min(),P[:,1].max()))
sy=1.0075
W=[copy.deepcopy(V[k]) for k in np.linspace(0,len(V)-1,min(150,len(V))).round().astype(int)]
for v in W: v['obj']=v['obj']*np.array([1,sy,1])
p,sd,rms=fit(W,'scale'); fa=np.mean([v['fa'] for v in W])
print(f'FIT (short side x{sy}, k1 k2): s {p[0]:.4f} +- {sd[0]:.4f}  -> f {p[0]*fa:.1f} vs ARKit {fa:.1f}  fy/fx {p[1]:.4f}  cx {p[2]:.1f} cy {p[3]:.1f}  k1 {p[4]:+.3f} k2 {p[5]:+.3f}  rms {rms:.3f}')
rng=np.random.default_rng(3); ss=[]
for _ in range(10):
    Wb=[copy.deepcopy(V[k]) for k in rng.choice(len(V),min(60,len(V)),replace=False)]
    for v in Wb: v['obj']=v['obj']*np.array([1,sy,1])
    ss.append(fit(Wb,'scale')[0][0])
print('bootstrap s: %.4f +- %.4f (range %.4f-%.4f)'%(np.mean(ss),np.std(ss),min(ss),max(ss)))
