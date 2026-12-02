import cv2,numpy as np,pickle,sys
D=pickle.load(open(sys.argv[1],'rb')); V=D['V']; obj=D['obj']
print('sharpness median all frames',np.median(D['sharp']).round(),' detected views median',np.median([v['sharp'] for v in V]).round())
H=np.zeros((4,3),int)
for v in V:
    for x,y in v['pts']: H[min(3,int(y/240)),min(2,int(x/240))]+=1
print('coverage (top..bottom x left..right)');print(H)
# per-image extreme coverage: fraction of views touching each border zone
P=np.vstack([v['pts'] for v in V]); print('corner extent x %.0f-%.0f / 720, y %.0f-%.0f / 960'%(P[:,0].min(),P[:,0].max(),P[:,1].min(),P[:,1].max()))
size=(720,960)
def cal(idx,flags=0):
    o=[obj]*len(idx); ip=[V[k]['pts'].astype(np.float32) for k in idx]
    rms,K,d,rv,tv=cv2.calibrateCamera(o,ip,size,None,None,flags=flags)
    return rms,K,d,rv,tv
idx=np.linspace(0,len(V)-1,60).round().astype(int)
rms,K,d,rv,tv=cal(idx)
ang=[];z=[]
for r,t in zip(rv,tv):
    R,_=cv2.Rodrigues(r); ang.append(np.degrees(np.arccos(abs(R[2,2])))); z.append(t[2,0])
print('tilt deg: min %.0f med %.0f max %.0f;  distance m: %.2f-%.2f'%(min(ang),np.median(ang),max(ang),min(z),max(z)))
fxa=np.mean([V[k]['fx'] for k in idx])
def rep(lbl,rms,K,d):
    print(f'{lbl:30s} rms {rms:.3f}  fx {K[0,0]:7.2f} ({100*(K[0,0]-fxa)/fxa:+.2f}%)  fy {K[1,1]:7.2f} ({100*(K[1,1]-fxa)/fxa:+.2f}%)  cx {K[0,2]:6.1f} cy {K[1,2]:6.1f}  k {np.round(d.ravel()[[0,1,4]],3)}')
print('ARKit fx (same frames) %.2f, cx 362.5 cy 484.2'%fxa)
rep('free, k1 k2 p k3',rms,K,d)
F2=cv2.CALIB_FIX_K3
r2=cal(idx,F2); rep('k1 k2 p (k3 fixed)',*r2[:3])
F3=cv2.CALIB_FIX_K3|cv2.CALIB_ZERO_TANGENT_DIST
r3=cal(idx,F3); rep('k1 k2 only',*r3[:3])
# stability: 10 random subsets of 40 views
rng=np.random.default_rng(0); fs=[];fys=[]
for _ in range(10):
    s=rng.choice(len(V),40,replace=False); r=cal(s,F2); fs.append(r[1][0,0]); fys.append(r[1][1,1])
print('subset stability (k3 fixed): fx %.1f +- %.1f, fy %.1f +- %.1f'%(np.mean(fs),np.std(fs),np.mean(fys),np.std(fys)))
# halves of the video
h=len(V)//2
for lbl,s in (('first half',np.linspace(0,h-1,40).round().astype(int)),('second half',np.linspace(h,len(V)-1,40).round().astype(int))):
    r=cal(s,F2); rep(lbl,*r[:3])
