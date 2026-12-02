"""Scale-model fit: f_frame = s * ARKit_fx(frame). Options: fix principal point to ARKit, square pixels."""
import cv2,numpy as np,pickle,sys
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
SY=1.0103  # measured: 5 squares = 176.8 mm (nominal 175)
def proj(X,rv,tv,f,fy,cx,cy,k1,k2):
    R,_=cv2.Rodrigues(rv); Y=X@R.T+tv; x=Y[:,0]/Y[:,2]; y=Y[:,1]/Y[:,2]; r2=x*x+y*y; d=1+k1*r2+k2*r2*r2
    return np.c_[f*x*d+cx,fy*y*d+cy]
def fit(V,free_pp=False,free_aspect=False,sy=SY,pp=(362.4,484.1)):
    names=['s','k1','k2']+(['cx','cy'] if free_pp else [])+(['a'] if free_aspect else []); G=len(names)
    x0=[1.0,0,0]+(list(pp) if free_pp else [])+([1.0] if free_aspect else [])
    Ks=np.array([[1,0,pp[0]],[0,1,pp[1]],[0,0,1.]])
    for v in V:
        K=Ks.copy(); K[0,0]=K[1,1]=v['fa']; o=v['obj']*np.array([1,sy,1])
        _,r,t=cv2.solvePnP(o,v['pts'],K,None); x0+=list(r.ravel())+list(t.ravel())
    objs=[v['obj']*np.array([1,sy,1]) for v in V]
    def res(x):
        g=dict(zip(names,x[:G])); cx,cy=(g['cx'],g['cy']) if free_pp else pp; a=g.get('a',1.0); out=[]
        for i,v in enumerate(V):
            f=g['s']*v['fa']; p=proj(objs[i],x[G+6*i:G+6*i+3],x[G+6*i+3:G+6*i+6],f,a*f,cx,cy,g['k1'],g['k2'])
            out.append((p-v['pts']).ravel())
        return np.concatenate(out)
    m=sum(2*len(v['pts']) for v in V); A=lil_matrix((m,G+6*len(V)),dtype=int); r0=0
    for i,v in enumerate(V):
        k=2*len(v['pts']); A[r0:r0+k,:G]=1; A[r0:r0+k,G+6*i:G+6*i+6]=1; r0+=k
    sol=least_squares(res,np.array(x0),jac_sparsity=A,x_scale='jac')
    J=sol.jac.toarray(); r=sol.fun; s2=r@r/(len(r)-len(sol.x)); sd=np.sqrt(np.diag(np.linalg.pinv(J.T@J)*s2)[:G])
    return dict(zip(names,sol.x[:G])),dict(zip(names,sd)),np.sqrt(2*np.mean(r**2))
def pick(V,n): return [V[k] for k in np.linspace(0,len(V)-1,min(n,len(V))).round().astype(int)]
def report(lbl,V,n=200,boots=10,**kw):
    p,sd,rms=fit(pick(V,n),**kw)
    rng=np.random.default_rng(0); ss=[fit([V[k] for k in rng.choice(len(V),min(80,len(V)),replace=False)],**kw)[0]['s'] for _ in range(boots)]
    extra=' '.join(f'{k} {v:.4f}' if k=='a' else f'{k} {v:+.3f}' if k in('k1','k2') else f'{k} {v:.1f}' for k,v in p.items() if k!='s')
    print(f'{lbl:42s} s {p["s"]:.4f} +-{sd["s"]:.4f} | bootstrap {np.mean(ss):.4f} +-{np.std(ss):.4f} | {extra} | rms {rms:.3f}',flush=True)
    return p
if __name__=='__main__':
    S=sys.argv[1]
    D={k:pickle.load(open(f'{S}/v{k}.pkl','rb')) for k in ('2207','2318','2325')}
    for k,V in D.items():
        fa=np.array([v['fa'] for v in V]); print(k,'views',len(V),'ARKit fx %.1f-%.1f'%(fa.min(),fa.max()))
    comb=D['2318']+D['2325']
    for lbl,V in (('23:25 full recording',D['2325']),('23:18 + 23:25 combined',comb),('22:07 autofocus video',D['2207'])):
        print('---',lbl)
        report('  constrained (ARKit centre, square px)',V)
        report('  centre free, square px',V,free_pp=True)
        report('  everything free',V,free_pp=True,free_aspect=True)
