"""python tools/scan.py FIRST LAST   looks for jumps, frozen frames and brightness pops in frames/ (cuts are expected to show up)"""
import cv2,sys,numpy as np,os
a,b=int(sys.argv[1]),int(sys.argv[2]); D=[];L=[];p=None
for f in range(a,b):
    im=cv2.imread(f'frames/{f:05d}.png'); 
    if im is None: print('missing',f); continue
    s=cv2.resize(im,(480,270),interpolation=cv2.INTER_AREA).astype(np.float32)
    L.append((f,s.mean()))
    if p is not None: D.append((f,np.abs(s-p).mean()))
    p=s
d=np.array([x[1] for x in D])
for i,(f,v) in enumerate(D):
    m=np.median(d[max(0,i-5):i+6])
    if v>2.2*m+.4 or v<.03: print(f, round(f/24,2),'diff',round(float(v),2),'median',round(float(m),2))
for (f,x),(g,y) in zip(L,L[1:]):
    if abs(x-y)>3: print('bright',g,round(float(y-x),1))
