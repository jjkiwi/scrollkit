"""Match drawn letters, with controls. Usage: match.py DATA"""
import sys,time,glob,os,numpy as np,cv2,zarr,torch
from concurrent.futures import ThreadPoolExecutor
sys.stdout.reconfigure(encoding="utf-8"); cv2.setNumThreads(1); D=sys.argv[1]; rng=np.random.default_rng(0); T0=time.time()
def arc(cx,cy,rx,ry,a,b,n=14): t=np.radians(np.linspace(a,b,n)); return [(cx+rx*np.cos(x),cy+ry*np.sin(x)) for x in t]
# hand-drawn skeletons of a Hellenistic/Roman literary bookhand: unit height, y down
G={"Α":[[(0,1),(.45,0)],[(.45,0),(.95,1)],[(.18,.62),(.72,.58)]],"Β":[[(0,0),(0,1)],arc(0,.25,.5,.25,-90,90),arc(0,.74,.6,.26,-90,90)],
"Γ":[[(0,1),(0,0),(.7,0)]],"Δ":[[(0,1),(.5,0),(1,1),(0,1)]],"Ε":[arc(.5,.5,.5,.5,-50,-310),[(.05,.5),(.7,.5)]],"Ζ":[[(0,0),(.75,0),(0,1),(.8,1)]],
"Η":[[(0,0),(0,1)],[(.75,0),(.75,1)],[(0,.45),(.75,.45)]],"Θ":[arc(.45,.5,.45,.5,0,360,24),[(.02,.5),(.88,.5)]],"Ι":[[(0,0),(0,1)]],
"Κ":[[(0,0),(0,1)],[(.7,0),(.02,.5),(.75,1)]],"Λ":[[(0,1),(.45,0)],[(.42,0),(.95,1)]],"Μ":[[(0,1),(.15,0),(.55,.65),(.95,0),(1.1,1)]],
"Ν":[[(0,1),(0,0),(.8,1),(.8,0)]],"Ξ":[[(0,0),(.7,0)],[(.08,.5),(.62,.5)],[(0,1),(.7,1)]],"Ο":[arc(.36,.45,.36,.38,0,360,24)],
"Π":[[(0,1),(0,0)],[(-.05,0),(.85,0)],[(.78,0),(.78,1)]],"Ρ":[[(0,0),(0,1.25)],arc(0,.27,.45,.27,-90,90)],"Σ":[arc(.5,.5,.5,.5,-50,-310)],
"Τ":[[(0,0),(.85,0)],[(.42,0),(.42,1)]],"Υ":[[(0,0),(.4,.5),(.8,0)],[(.4,.5),(.4,1.1)]],"Φ":[arc(.45,.5,.45,.32,0,360,24),[(.45,-.25),(.45,1.25)]],
"Χ":[[(0,0),(.8,1)],[(.8,0),(0,1)]],"Ψ":[[(0,0),(.1,.45),(.45,.6),(.8,.45),(.9,0)],[(.45,-.2),(.45,1.25)]],"Ω":[arc(.3,.55,.3,.42,-120,-360,12)+arc(.9,.55,.3,.42,180,420-480+0,12)[:0],arc(.88,.55,.3,.42,180,-60,12)]}
L=list(G); H0=30  # 1 px = 8 scan voxels; 30 px = 1.9 mm
def draw(l,h,ws,sh,w,jit=0,pad=5):
    P=[np.array(s,float) for s in G[l]]
    if jit: P=[p+rng.normal(0,jit,p.shape)*(.4 if len(p)>8 else 1)+rng.normal(0,jit,2) for p in P]
    P=[np.c_[(p[:,0]*ws+sh*(.5-p[:,1]))*h,p[:,1]*h] for p in P]; A=np.vstack(P); o=A.min(0)-pad; s=np.ceil(A.max(0)+pad-o).astype(int)
    m=np.zeros((s[1],s[0]),np.float32)
    for p in P: cv2.polylines(m,[np.round((p-o)*16).astype(np.int32)],False,1.,w,cv2.LINE_8,4)
    return cv2.GaussianBlur(m,(0,0),1.8)
TM=[(i,draw(l,h,ws,sh,5)) for i,l in enumerate(L) for h in(24,29,34) for ws in(.85,1.1) for sh in(-.12,.12)]
def feats(p):
    r=np.full(len(L),-1.,np.float32); q=cv2.copyMakeBorder(p,8,8,8,8,cv2.BORDER_REPLICATE)
    for i,t in TM:
        if t.shape[0]>q.shape[0] or t.shape[1]>q.shape[1]: continue
        c=cv2.matchTemplate(q,t,cv2.TM_CCOEFF_NORMED); r[i]=max(r[i],c.max())
    return r
S=(46,44)
z=np.load(f"{D}/all.npz"); ks=("a_july","a_nov","b_july","b_nov"); sm=lambda a:cv2.resize(a.astype(np.float32),None,fx=.125,fy=.125,interpolation=cv2.INTER_AREA)
M={k:sm(z[k]) for k in ks}; M["scan2024"]=(M["a_july"]+M["a_nov"])/2; M["scan2026"]=(M["b_july"]+M["b_nov"])/2; M["all"]=(M["scan2024"]+M["scan2026"])/2
# background texture and controls from elsewhere in the whole segment
F=[np.asarray(zarr.open_group(p,mode="r")["0"][8000:10048,2000:10192]) for p in sorted(glob.glob(os.path.expanduser("~/.scrollkit/cache/predictions/PHerc0172*.zarr")))]
bgm=sum(sm(f) for f in F)/4; lo=np.percentile(bgm,60)
def synth(l):
    t=draw(l,rng.uniform(23,35),rng.uniform(.8,1.2),rng.uniform(-.15,.15),int(rng.integers(4,8)),jit=.05,pad=2)
    m=np.zeros(S,np.float32); hh,ww=min(t.shape[0],S[0]),min(t.shape[1],S[1]); y=rng.integers(0,S[0]-hh+1); x=rng.integers(0,S[1]-ww+1); m[y:y+hh,x:x+ww]=t[:hh,:ww]
    drop=cv2.GaussianBlur(rng.normal(size=S).astype(np.float32),(0,0),rng.uniform(3,5)); drop=(drop-drop.mean())/drop.std()
    m=m*np.clip(.5+1.5*(drop+rng.uniform(-.3,1.0)),0,1); m=cv2.GaussianBlur(m,(0,0),rng.uniform(.5,1.5))
    yy=rng.integers(0,bgm.shape[0]-S[0]); xx=rng.integers(0,bgm.shape[1]-S[1]); b=np.minimum(bgm[yy:yy+S[0],xx:xx+S[1]],lo+40)
    return b+m/max(m.max(),.3)*140
N=90; Y=np.repeat(np.arange(len(L)),N); X=[synth(L[i]) for i in Y]
nul=[]                                          # shapes that are NOT letters: real blobs, turned by 90 deg and mirrored
while len(nul)<300:
    yy=rng.integers(0,bgm.shape[0]-46); xx=rng.integers(0,bgm.shape[1]-46); b=bgm[yy:yy+46,xx:xx+46]
    if (b>125).mean()>.08: nul.append(np.rot90(b)[:, :44][:,::-1].copy())
with ThreadPoolExecutor(6) as p: FX=np.array(list(p.map(feats,X))); FN=np.array(list(p.map(feats,nul)))
print("features",FX.shape,round(time.time()-T0),"s"); 
A=torch.tensor(np.r_[FX,FN]); B=torch.tensor(np.r_[Y,np.full(len(FN),len(L))]); mu,sd=A.mean(0),A.std(0); A=(A-mu)/sd
perm=torch.randperm(len(A),generator=torch.Generator().manual_seed(0)); te,tr=perm[:len(A)//4],perm[len(A)//4:]
torch.manual_seed(0); W=torch.nn.Linear(24,25); opt=torch.optim.Adam(W.parameters(),.03,weight_decay=1e-3)
for _ in range(500): opt.zero_grad(); torch.nn.functional.cross_entropy(W(A[tr]),B[tr]).backward(); opt.step()
with torch.no_grad(): P=W(A[te]).softmax(1); ok=(P.argmax(1)==B[te]); c=P.max(1).values
print("synthetic held-out top1 %.2f top3 %.2f (chance .04)"%(ok.float().mean(),(P.topk(3).indices==B[te][:,None]).any(1).float().mean()))
for a,b in((0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1)): s=(c>=a)&(c<b); print(f"  stated {a}-{b}: n={int(s.sum())} right={ok[s].float().mean():.2f}")
isn=B[te]==24; print("non-letters called a letter with p>.4: %.2f"%((P[isn][:,:24].max(1).values>.4).float().mean()))
print("best raw correlation: synth median %.2f, non-letter median %.2f"%(np.median(FX.max(1)),np.median(FN.max(1))))
BX={1:(3540,3910,5590,5925),2:(4015,4195,5620,5880),3:(4200,4410,5600,5890),4:(4430,4740,5540,5860),5:(4810,5030,5570,5970),6:(5050,5245,5570,5850),7:(5260,5575,5500,5860),8:(5590,5890,5560,5820)}
def show(f): 
    with torch.no_grad(): q=W((torch.tensor(f)-mu)/sd).softmax(0)
    t=q.topk(4); return " ".join(f"{(L+['-'])[i]}{v*100:.0f}" for v,i in zip(t.values,t.indices)),q
for n,(x0,x1,y0,y1) in BX.items():
    print(f"\nsign {n} x{x0}-{x1}")
    for k in("scan2024","scan2026","a_july","a_nov","b_july","b_nov","all"):
        cx,cy=((x0+x1)/2-3456)/8,((y0+y1)/2-5248)/8; hw=max((x1-x0)/16+3,17); a=M[k][max(0,int(cy-23)):int(cy+23),max(0,int(cx-hw)):int(cx+hw)]
        f=feats(a); s,_=show(f); print(f"  {k:9s} r={f.max():.2f} best-fit {L[int(f.argmax())]} | {s}")
print(round(time.time()-T0),"s")
# agreement control: same letter from both scans, here vs in rotated (non-letter) blobs
pair=[(k,M[k]) for k in("scan2024","scan2026")]
big=[(sm(F[0])+sm(F[1]))/2,(sm(F[2])+sm(F[3]))/2]; c=0;n=0
while n<200:
    yy=rng.integers(0,bgm.shape[0]-46); xx=rng.integers(0,bgm.shape[1]-46)
    if (bgm[yy:yy+46,xx:xx+46]>125).mean()<.08: continue
    q=[show(feats(np.rot90(b[yy:yy+46,xx:xx+46])[:,:44][:,::-1].copy()))[1][:24].argmax().item() for b in big]; n+=1; c+=q[0]==q[1]
print("\nrotated non-letters: both scans name the same letter in %.0f%%"%(100*c/n))
