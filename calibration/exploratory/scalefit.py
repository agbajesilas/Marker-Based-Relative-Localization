"""Fit true focal = s * ARKit per-frame focal, with shared aspect, principal point, k1,k2."""
import sys,cv2,numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
sys.path.insert(0,'.')
from r3d_io import R3DReader

def load_views(path, step=4, min_corners=20):
    rd=R3DReader(path); pf=np.array(rd.meta['perFrameIntrinsicCoeffs'])
    d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    b=cv2.aruco.CharucoBoard((7,5),0.035,0.026,d); det=cv2.aruco.CharucoDetector(b)
    V=[]
    for j in range(0,len(rd.frame_ids),step):
        g=cv2.cvtColor(rd.rgb(rd.frame_ids[j]),cv2.COLOR_BGR2GRAY)
        cc,ci,_,_=det.detectBoard(g)
        if ci is None or len(ci)<min_corners: continue
        o,p=b.matchImagePoints(cc,ci)
        V.append(dict(fa=pf[j,0],obj=o.reshape(-1,3),pts=p.reshape(-1,2),sharp=cv2.Laplacian(g,cv2.CV_64F).var()))
    return V

def project(X,rv,tv,f,fy,cx,cy,k1,k2):
    R,_=cv2.Rodrigues(rv); Y=X@R.T+tv
    x=Y[:,0]/Y[:,2]; y=Y[:,1]/Y[:,2]; r2=x*x+y*y; dd=1+k1*r2+k2*r2*r2
    return np.c_[f*x*dd+cx, fy*y*dd+cy]

def fit(V, mode='scale'):
    n=len(V); G=6
    init=[]
    K0=np.array([[V[0]['fa'],0,362.5],[0,V[0]['fa'],484.2],[0,0,1]])
    for v in V:
        K0[0,0]=K0[1,1]=v['fa']
        _,r,t=cv2.solvePnP(v['obj'],v['pts'],K0,None); init+= list(r.ravel())+list(t.ravel())
    g0=[1.0,1.0,362.5,484.2,0.0,0.0] if mode=='scale' else [V[0]['fa'],1.0,362.5,484.2,0,0]
    x0=np.r_[g0,init]
    def res(x):
        s,a,cx,cy,k1,k2=x[:G]; out=[]
        for i,v in enumerate(V):
            f=s*v['fa'] if mode=='scale' else s
            p=project(v['obj'],x[G+6*i:G+6*i+3],x[G+6*i+3:G+6*i+6],f,a*f,cx,cy,k1,k2)
            out.append((p-v['pts']).ravel())
        return np.concatenate(out)
    m=sum(2*len(v['pts']) for v in V); A=lil_matrix((m,G+6*n),dtype=int); r0=0
    for i,v in enumerate(V):
        k=2*len(v['pts']); A[r0:r0+k,:G]=1; A[r0:r0+k,G+6*i:G+6*i+6]=1; r0+=k
    sol=least_squares(res,x0,jac_sparsity=A,x_scale='jac',method='trf')
    J=sol.jac.toarray(); r=sol.fun; dof=len(r)-len(sol.x); s2=r@r/dof
    cov=np.linalg.pinv(J.T@J)*s2; sd=np.sqrt(np.diag(cov)[:G])
    return sol.x[:G], sd, np.sqrt(np.mean(r**2)*2)

if __name__=='__main__':
    V=load_views(sys.argv[1])
    fa=np.array([v['fa'] for v in V]); print('views',len(V),'ARKit fx range %.1f-%.1f'%(fa.min(),fa.max()))
    sel=np.linspace(0,len(V)-1,min(150,len(V))).round().astype(int); W=[V[k] for k in sel]
    for mode in ('scale','fixed'):
        p,sd,rms=fit(W,mode)
        lab='f = s * ARKit_fx(frame)' if mode=='scale' else 'one fixed f (classic)'
        print(f'{lab:26s} rms {rms:.3f}px  s/f {p[0]:.4f} +- {sd[0]:.4f}  fy/fx {p[1]:.4f}  cx {p[2]:.1f} cy {p[3]:.1f}  k1 {p[4]:+.3f} k2 {p[5]:+.3f}')
    rng=np.random.default_rng(1); ss=[]
    for _ in range(8):
        W=[V[k] for k in rng.choice(len(V),80,replace=False)]; ss.append(fit(W,'scale')[0][0])
    print('bootstrap s over 8 random 80-view subsets: %.4f +- %.4f  (range %.4f-%.4f)'%(np.mean(ss),np.std(ss),min(ss),max(ss)))
    lo=[v for v in V if v['fa']<708]; hi=[v for v in V if v['fa']>=712]
    for lab,W in (('ARKit fx < 708',lo),('ARKit fx >= 712',hi)):
        W=[W[k] for k in np.linspace(0,len(W)-1,min(80,len(W))).round().astype(int)]
        p,sd,_=fit(W,'scale'); print(f'  {lab}: s {p[0]:.4f} +- {sd[0]:.4f}')
