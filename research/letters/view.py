"""Render combined layers with ink outlines. Usage: view.py DATA"""
import sys,numpy as np,cv2
D=sys.argv[1]; z=np.load(f"{D}/all.npz"); X0,Y0=3456,5248
ys=slice(5480-Y0,6060-Y0)
def norm(a):
    a=a.astype(np.float32); bg=cv2.GaussianBlur(a,(0,0),60); a=a-bg; s=np.percentile(abs(a),97); return np.clip(127+a/s*115,0,255).astype(np.uint8)
v=[z[k][16:21].mean(0) for k in("v2024","v2026")]
raw=norm(sum((a-a.mean())/a.std() for a in v)); np.save(f"{D}/raw.npy",raw)
m=sum(z[k].astype(np.float32) for k in("a_july","a_nov","b_july","b_nov"))/4; np.save(f"{D}/ink.npy",m)
for i,(a,b) in enumerate(((0,1408),(1408,2816))):
    s=np.s_[ys,a:b]
    r=cv2.cvtColor(raw[s],cv2.COLOR_GRAY2BGR); rl=cv2.cvtColor(norm(cv2.GaussianBlur(raw,(0,0),7))[s],cv2.COLOR_GRAY2BGR)
    k=cv2.cvtColor((255-m[s]).astype(np.uint8),cv2.COLOR_GRAY2BGR)
    c,_=cv2.findContours((m[s]>125).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE); r2=r.copy(); cv2.drawContours(r2,c,-1,(0,0,255),2)
    for q in(r,r2,rl,k):
        for x in range(0,b-a,200): cv2.putText(q,str(X0+a+x),(x+2,14),0,.45,(0,120,255),1); cv2.line(q,(x,0),(x,8),(0,120,255),1)
    cv2.imwrite(f"{D}/half{i}.png",np.vstack([k,r2,r]))
