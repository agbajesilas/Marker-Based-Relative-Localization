"""Detect ChArUco corners in every <step>-th frame of a Record3D calibration recording.
Usage: python3 calibration/dump.py <recording.r3d> <step> <out.pkl> [square_m] [marker_m]
The screen calibration used: dump.py 2026-11-28--00-21-32.r3d 3 detections_2026-11-28--00-21-32.pkl 0.0616 0.0458"""
import os,sys,cv2,numpy as np,pickle
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","src"))
from r3d_io import R3DReader
path,step,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]
rd=R3DReader(path); pf=np.array(rd.meta['perFrameIntrinsicCoeffs'])
d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
sq=float(sys.argv[4]) if len(sys.argv)>4 else 0.035; mk=float(sys.argv[5]) if len(sys.argv)>5 else 0.026
b=cv2.aruco.CharucoBoard((7,5),sq,mk,d); det=cv2.aruco.CharucoDetector(b)
V=[]
for j in range(0,len(rd.frame_ids),step):
    g=cv2.cvtColor(rd.rgb(rd.frame_ids[j]),cv2.COLOR_BGR2GRAY)
    cc,ci,_,_=det.detectBoard(g)
    if ci is None or len(ci)<12: continue
    o,p=b.matchImagePoints(cc,ci)
    V.append(dict(j=j,fa=pf[j,0],obj=o.reshape(-1,3),pts=p.reshape(-1,2),n=len(ci)))
pickle.dump(V,open(out,'wb')); print(out,len(V))
