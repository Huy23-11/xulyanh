"""
hard_negative_mining.py - Tìm ảnh other bị nhầm thành dog/cat
Cách dùng: python hard_negative_mining.py
"""
import numpy as np, cv2, os, pickle

TRAIN_DIR="train"; MODEL_PATH="knn_model.pkl"
CLASSES=["dog","cat","other"]; AUG_MARKER="_aug"
WIN_SIZE=64; CONF_THRESH=0.6
N_BINS=9; CELL_SIZE=8; CPB=2
N_CELLS=WIN_SIZE//CELL_SIZE; N_BLOCKS=N_CELLS-CPB+1

def extract_hog(patch):
    def _g(i): return 0.299*i[:,:,2].astype(float)+0.587*i[:,:,1].astype(float)+0.114*i[:,:,0].astype(float) if i.ndim==3 else i.astype(float)
    def _grad(g):
        h,w=g.shape; p=np.pad(g,1,mode='reflect')
        Gx=p[1:h+1,2:w+2]-p[1:h+1,0:w]; Gy=p[2:h+2,1:w+1]-p[0:h,1:w+1]
        mag=np.sqrt(Gx**2+Gy**2); ang=np.degrees(np.arctan2(np.abs(Gy),np.abs(Gx)))
        return mag,np.clip(np.where(Gx<0,180-ang,ang),0,179.9)
    def resize(im,nh,nw):
        oh,ow=im.shape[:2]; ic=(im.ndim==3)
        rs=np.clip((np.arange(nh)+.5)*(oh/nh)-.5,0,oh-1)
        cs=np.clip((np.arange(nw)+.5)*(ow/nw)-.5,0,ow-1)
        r0=np.floor(rs).astype(int); c0=np.floor(cs).astype(int)
        r1=np.minimum(r0+1,oh-1); c1=np.minimum(c0+1,ow-1)
        dr=(rs-r0).reshape(-1,1); dc=(cs-c0).reshape(1,-1)
        img=im.astype(float)
        if ic: dr=dr[:,:,None]; dc=dc[:,:,None]
        return np.clip((1-dr)*(1-dc)*img[r0[:,None],c0[None,:]]
                       +dr*(1-dc)*img[r1[:,None],c0[None,:]]
                       +(1-dr)*dc*img[r0[:,None],c1[None,:]]
                       +dr*dc*img[r1[:,None],c1[None,:]],0,255).astype(np.uint8)
    p=resize(patch,WIN_SIZE,WIN_SIZE); gray=_g(p); mag,ang=_grad(gray)
    bw=180/N_BINS; ch=np.zeros((N_CELLS,N_CELLS,N_BINS))
    for cy in range(N_CELLS):
        for cx in range(N_CELLS):
            m=mag[cy*CELL_SIZE:(cy+1)*CELL_SIZE,cx*CELL_SIZE:(cx+1)*CELL_SIZE]
            a=ang[cy*CELL_SIZE:(cy+1)*CELL_SIZE,cx*CELL_SIZE:(cx+1)*CELL_SIZE]
            lo=(a/bw).astype(int)%N_BINS; hi=(lo+1)%N_BINS; wh=(a/bw)-np.floor(a/bw); wl=1-wh
            for b in range(N_BINS): ch[cy,cx,b]+=np.sum(m*(lo==b)*wl)+np.sum(m*(hi==b)*wh)
    eps=1e-6; feats=[]
    for by in range(N_BLOCKS):
        for bx in range(N_BLOCKS):
            b=ch[by:by+CPB,bx:bx+CPB,:].flatten()
            b=b/np.sqrt(np.dot(b,b)+eps**2); b=np.clip(b,0,.2); b=b/np.sqrt(np.dot(b,b)+eps**2); feats.append(b)
    return np.concatenate(feats)

def predict(x,Xt,yt,k):
    d=np.sqrt(np.sum((Xt-x)**2,axis=1)); ki=np.argsort(d)[:k]
    w=1/(d[ki]+1e-6); v=np.zeros(len(CLASSES))
    for l,ww in zip(yt[ki],w): v[l]+=ww
    best=int(np.argmax(v)); return best,v[best]/v.sum()

with open(MODEL_PATH,'rb') as f: d=pickle.load(f)
Xt,yt,k=d['X_train'],d['y_train'],d['k']
out_dir=os.path.join("debug_output","hard_negatives"); os.makedirs(out_dir,exist_ok=True)
files=sorted([f for f in os.listdir(os.path.join(TRAIN_DIR,"other"))
              if f.lower().endswith(('.jpg','.png')) and AUG_MARKER not in f])
print(f"\nKiem tra {len(files)} anh other goc...\n")
fp=[]
for fname in files:
    fpath=os.path.join(TRAIN_DIR,"other",fname); img=cv2.imread(fpath)
    if img is None: continue
    pred,conf=predict(extract_hog(img),Xt,yt,k)
    if pred!=2 and conf>=CONF_THRESH:
        fp.append((fpath,fname,CLASSES[pred],conf))
        cv2.imwrite(os.path.join(out_dir,f"FP_{CLASSES[pred]}_{conf:.2f}_{fname}"),img)

print(f"Tim thay {len(fp)} false positive (other bi nham):")
for _,fname,cls,conf in fp: print(f"  {fname}  ->  {cls}  ({conf:.1%})")
print(f"\nAnh FP luu tai: {out_dir}/")
print("Them anh nen tuong tu vao train/other/ roi chay lai test_step05_knn.py")