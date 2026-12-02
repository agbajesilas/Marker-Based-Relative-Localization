import sys,cv2,numpy as np,pickle
sys.path.insert(0,'.')
from r3d_io import R3DReader
rd=R3DReader(sys.argv[1]); out=sys.argv[2]; stride=int(sys.argv[3])
pf=np.array(rd.meta['perFrameIntrinsicCoeffs'])
obj=np.zeros((54,3),np.float32); obj[:,:2]=np.mgrid[0:9,0:6].T.reshape(-1,2)*0.025
V=[];n_tried=0;sharp=[]
for j in range(0,len(rd.frame_ids),stride):
    i=rd.frame_ids[j]; g=cv2.cvtColor(rd.rgb(i),cv2.COLOR_BGR2GRAY); n_tried+=1
    sharp.append(cv2.Laplacian(g,cv2.CV_64F).var())
    ok,c=cv2.findChessboardCornersSB(g,(9,6),flags=cv2.CALIB_CB_EXHAUSTIVE|cv2.CALIB_CB_ACCURACY)
    if not ok:
        ok,c=cv2.findChessboardCornersSB(g,(6,9),flags=cv2.CALIB_CB_EXHAUSTIVE|cv2.CALIB_CB_ACCURACY)
        if ok: c=None  # orientation differs; skip for consistency
    if ok and c is not None:
        V.append(dict(i=i,fx=pf[j,0],pts=c.reshape(-1,2),sharp=sharp[-1]))
pickle.dump(dict(V=V,obj=obj,n_tried=n_tried,sharp=sharp),open(out,'wb'))
print('tried',n_tried,'detected',len(V))
