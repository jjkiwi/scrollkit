"""Match with real Herculaneum letters. Usage: match_real.py DATA MASKS"""
import sys
from pathlib import Path
src=Path(__file__).with_name("match.py").read_text(encoding="utf-8"); exec(src.split("N=90;")[0])
MD=sys.argv[2]; R={}
def comp(i,k=1):
    m=(cv2.imread(f"{MD}/{i:02d}.png",0)>0).astype(np.uint8); m=cv2.resize(m,None,fx=.1,fy=.1,interpolation=cv2.INTER_AREA)
    n,lab,st,_=cv2.connectedComponentsWithStats(m); o=sorted(sorted(range(1,n),key=lambda j:-st[j,4])[:k],key=lambda j:st[j,0])
    return [(lab[st[j,1]:st[j,1]+st[j,3],st[j,0]:st[j,0]+st[j,2]]==j).astype(np.float32) for j in o]
for i,l in ((0,"Ε"),(1,"Λ"),(3,"Π"),(4,"Φ"),(5,"Δ"),(6,"Κ"),(7,"Ο"),(8,"Ρ"),(9,"Σ"),(10,"Η"),(12,"Ν"),(13,"Ν")): R.setdefault(l,[]).append(comp(i)[0])
# the epsilon's middle bar is a separate component
e=comp(0,2); m0=(cv2.imread(f"{MD}/00.png",0)>0).astype(np.uint8); R["Ε"]=[cv2.resize(m0,None,fx=.1,fy=.1,interpolation=cv2.INTER_AREA).astype(np.float32)]
a,b=comp(11,2); R["Ι"]=[a]; R["Τ"]=[b]; print("real letters:",len(R),"types")
def real(l,h,ws,sh,pad=5,j=None):
    m=R[l][rng.integers(len(R[l])) if j is None else j]; k=h/m.shape[0]; W0=int(m.shape[1]*k*ws+abs(sh)*h+2*pad+1); H1=int(h+2*pad+1)
    A=np.float32([[k*ws,-sh*k,pad+max(sh,0)*h],[0,k,pad]]); m=cv2.GaussianBlur(m,(0,0),max(.3/k,.1))
    return cv2.GaussianBlur(cv2.warpAffine(m,A,(W0,H1)),(0,0),1.8)
drawn0=draw
def make(l,which):
    if which=="real" and l in R:
        fake=lambda l,h,ws,sh,w,jit=0,pad=5: real(l,h,ws,sh,pad)
        globals()["draw"]=fake; s=synth(l); globals()["draw"]=drawn0; return s
    return synth(l)
rl=list(R); TM_old=TM
TM_new=TM+[(L.index(l),real(l,h,ws,sh,j=j)) for l in rl for j in range(len(R[l])) for h in(24,29,34) for ws in(.85,1.1) for sh in(-.1,.1)]
def bank(X,t):
    global TM; TM=t
    with ThreadPoolExecutor(6) as p: return torch.tensor(np.array(list(p.map(feats,X))))
nul=[]
while len(nul)<500:
    yy=rng.integers(0,bgm.shape[0]-46); xx=rng.integers(0,bgm.shape[1]-46); b=bgm[yy:yy+46,xx:xx+46]
    if (b>125).mean()>.08: nul.append(np.rot90(b)[:, :44][:,::-1].copy())
N=70; Yd=np.repeat(np.arange(24),N); Xd=[make(L[i],"drawn") for i in Yd]; Yr=np.repeat([L.index(l) for l in rl],N); Xr=[make(L[i],"real") for i in Yr]
def fit(A,B):
    mu,sd=A.mean(0),A.std(0); torch.manual_seed(0); W=torch.nn.Linear(24,25); o=torch.optim.Adam(W.parameters(),.03,weight_decay=1e-3); w=torch.ones(25)
    for _ in range(500): o.zero_grad(); torch.nn.functional.cross_entropy(W((A-mu)/sd),B).backward(); o.step()
    return lambda f: W((f-mu)/sd).softmax(-1).detach()
def rep(n,P,B):
    c,i=P.max(1); ok=(i==B).float(); print(f"{n}: top1 {ok.mean():.2f} top3 {(P.topk(3).indices==B[:,None]).any(1).float().mean():.2f} | mean stated {c.mean():.2f} | "+" ".join(f"{a:.1f}+:{ok[(c>=a)&(c<a+.2)].mean():.2f}(n{int(((c>=a)&(c<a+.2)).sum())})" for a in(.2,.4,.6,.8)))
tY=lambda y:torch.tensor(np.r_[y])
o_d,o_r,o_n=bank(Xd,TM_old),bank(Xr,TM_old),bank(nul,TM_old); ev=torch.arange(len(Yd))%4==0; er=torch.arange(len(Yr))%4==0; en=torch.arange(500)%4==0
old=fit(torch.cat([o_d[~ev],o_n[~en]]),torch.cat([tY(Yd)[~ev],torch.full((375,),24)]))
rep("OLD on drawn letters",old(o_d[ev]),tY(Yd)[ev]); rep("OLD on REAL letters ",old(o_r),tY(Yr))
n_d,n_r,n_n=bank(Xd,TM_new),bank(Xr,TM_new),bank(nul,TM_new)
new=fit(torch.cat([n_d[~ev],n_r[~er],n_n[~en]]),torch.cat([tY(Yd)[~ev],tY(Yr)[~er],torch.full((375,),24)]))
rep("NEW on real (same glyphs, optimistic)",new(n_r[er]),tY(Yr)[er]); rep("NEW on drawn",new(n_d[ev]),tY(Yd)[ev]); q=new(n_n[en]); print("NEW: non-letters named with p>.4: %.2f"%(q[:,:24].max(1).values>.4).float().mean())
print(round(time.time()-T0),"s")
BX={1:(3540,3910,5590,5925),2:(4015,4195,5620,5880),3:(4200,4410,5600,5890),4:(4430,4740,5540,5860),5:(4810,5030,5570,5970),6:(5050,5245,5570,5850),7:(5260,5575,5500,5860),8:(5590,5890,5560,5820)}
fm=lambda q:" ".join(f"{(L+['-'])[i]}{v*100:.0f}" for v,i in zip(*[t.tolist() for t in q.topk(4)]))
def cut(k,n):
    x0,x1,y0,y1=BX[n]; cx,cy=((x0+x1)/2-3456)/8,((y0+y1)/2-5248)/8; hw=max((x1-x0)/16+3,17); return M[k][max(0,int(cy-23)):int(cy+23),max(0,int(cx-hw)):int(cx+hw)]
ag=0
for n in BX:
    f=bank([cut(k,n) for k in("scan2024","scan2026","all")],TM_new); q=new(f); ag+=int(q[0][:24].argmax()==q[1][:24].argmax()); print(n,"| all:",fm(q[2]),"| 2024:",fm(q[0]),"| 2026:",fm(q[1]))
big=[(sm(F[0])+sm(F[1]))/2,(sm(F[2])+sm(F[3]))/2]; pr=[[],[]]
while len(pr[0])<400:
    yy=rng.integers(0,bgm.shape[0]-46); xx=rng.integers(0,bgm.shape[1]-46)
    if (bgm[yy:yy+46,xx:xx+46]>125).mean()>=.08:
        for u,bb in zip(pr,big): u.append(np.rot90(bb[yy:yy+46,xx:xx+46])[:,:44][:,::-1].copy())
qa,qb=[new(bank(u,TM_new))[:,:24].argmax(1) for u in pr]; print("scans agree here: %d/8; rotated non-letters agree: %.0f%%"%(ag,100*(qa==qb).float().mean())); print(round(time.time()-T0),"s")
