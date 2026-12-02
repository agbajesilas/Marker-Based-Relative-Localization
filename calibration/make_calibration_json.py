"""Builds calibration_screen.json from the cached ChArUco detections of the screen recording
2026-11-28--00-21-32 (board on monitor: square 61.6 mm, marker 45.8 mm, measured, no stretch).
Full OpenCV model (k1 k2 p1 p2 k3), 150 views spread over the recording.
mode=arkit_ratio: estimate_distance.py keeps ARKit's per-frame K and multiplies fx, fy by the
calibrated/ARKit ratio measured here; cx, cy and distortion come from this calibration."""
import json,pickle,sys,os
import numpy as np,cv2
here=os.path.dirname(os.path.abspath(__file__))
V=pickle.load(open(os.path.join(here,'detections_2026-11-28--00-21-32.pkl'),'rb'))
sel=np.linspace(0,len(V)-1,150).round().astype(int); W=[V[k] for k in sel]
rms,K,d,_,_=cv2.calibrateCamera([v['obj'].astype(np.float32) for v in W],[v['pts'].astype(np.float32) for v in W],(720,960),None,None)
fa=float(np.mean([v['fa'] for v in W]))
rng=np.random.default_rng(5); fs=[]
for _ in range(8):
    s=rng.choice(len(V),60,replace=False)
    fs.append(cv2.calibrateCamera([V[k]['obj'].astype(np.float32) for k in s],[V[k]['pts'].astype(np.float32) for k in s],(720,960),None,None)[1][0,0])
Kr=[[fa,0,362.4],[0,fa,483.9],[0,0,1]]
out={"mode":"arkit_ratio","source":"2026-11-28--00-21-32.r3d (ChArUco on monitor, focus locked)",
     "image_size_wh":[720,960],"n_views":len(W),"rms_px":float(rms),"K":K.tolist(),
     "dist_k1k2p1p2k3":d.ravel().tolist(),"K_record3d":Kr,"arkit_fx_mean":fa,
     "ratio_fx":float(K[0,0]/fa),"ratio_fy":float(K[1,1]/fa),
     "fx_subset_sd_px":float(np.std(fs)),
     "board":{"cols":7,"rows":5,"square_mm":61.6,"marker_mm":45.8,"dict":"DICT_5X5_100"}}
json.dump(out,open(os.path.join(here,'calibration_screen.json'),'w'),indent=2)
print(json.dumps({k:out[k] for k in ('rms_px','arkit_fx_mean','ratio_fx','ratio_fy','fx_subset_sd_px')},indent=1)); print('K',np.round(K,1).tolist(),'dist',np.round(d.ravel(),4).tolist())
