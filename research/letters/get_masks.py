"""Fetch the 14 ink masks. Usage: get_masks.py MASKS DATA"""
import sys,json,urllib.request,urllib.parse,numpy as np,cv2
out,D=sys.argv[1:3]; R="https://huggingface.co/"
s=json.load(urllib.request.urlopen(R+"api/datasets/scrollprize/profilometer?blobs=true",timeout=30))["siblings"]
f=[x for x in s if x["rfilename"].endswith("_label.png")]; print(len(f),"masks",round(sum(x["size"] for x in f)/1e6,2),"MB")
tiles=[]
for i,x in enumerate(sorted(f,key=lambda x:x["rfilename"])):
    b=urllib.request.urlopen(R+"datasets/scrollprize/profilometer/resolve/main/"+urllib.parse.quote(x["rfilename"]),timeout=40).read(); assert b[:4]==b"\x89PNG" and len(b)==x["size"]
    open(f"{out}/{i:02d}.png","wb").write(b); m=cv2.imdecode(np.frombuffer(b,np.uint8),0); print(i,x["rfilename"].encode("unicode_escape").decode(),m.shape,round((m>0).mean(),2))
    k=230/max(m.shape); t=np.full((250,240),128,np.uint8); r=cv2.resize(255-(m>0).astype(np.uint8)*255,None,fx=k,fy=k,interpolation=cv2.INTER_AREA); t[15:15+r.shape[0],5:5+r.shape[1]]=r; cv2.putText(t,str(i),(2,13),0,.5,255,1); tiles.append(t)
while len(tiles)%7: tiles.append(np.full((250,240),128,np.uint8))
cv2.imwrite(f"{D}/masks.png",np.vstack([np.hstack(tiles[a:a+7]) for a in range(0,len(tiles),7)]))
