import json,sys,csv,glob,numpy as np
from collections import Counter
src,out=sys.argv[1],sys.argv[2]; C=sys.argv[3].split(','); BN=2000
def iou(b,G):
    w=np.clip(np.minimum(G[:,2],b[2])-np.maximum(G[:,0],b[0]),0,None)*np.clip(np.minimum(G[:,3],b[3])-np.maximum(G[:,1],b[1]),0,None)
    return w/((G[:,2]-G[:,0])*(G[:,3]-G[:,1])+(b[2]-b[0])*(b[3]-b[1])-w)
gt=[];P={};names=[];luma={}
def rows():
    if src.endswith('.json'):
        d=json.load(open(src))
        for i,g in enumerate(d['gt']): yield {'name':str(i),'gt':g,'pred':{m:p[i] for m,p in d['pred'].items()}}
    else:
        for f in sorted(glob.glob(src+'/part*.jsonl')):
            for l in open(f): yield json.loads(l)
R={}  # (m,c)->lists img,score,hit
ng={c:[] for c in C}; fixed={}
for i,d in enumerate(rows()):
    names.append(d['name'])
    GB={c:np.array([b for k,b in d['gt'] if k==c],float).reshape(-1,4) for c in C}
    for c in C: ng[c].append(len(GB[c]))
    for m,p in d['pred'].items():
        for c in C:
            G=GB[c]; used=np.zeros(len(G),bool); L=R.setdefault((m,c),([],[],[])); F=fixed.setdefault((m,c),[0,0])
            for s,b in sorted([(s,b) for k,s,b in p if k==c],key=lambda t:-t[0]):
                h=0
                if len(G):
                    u=iou(b,G); u[used]=-1; j=u.argmax()
                    if u[j]>=.5: used[j]=True;h=1
                L[0].append(i);L[1].append(s);L[2].append(h)
                if s>=.25: F[1-h]+=1
        if 'luma' in d: luma.setdefault(m,[]).append(d['luma'][m])
n=len(names); assert len(set(names))==n; ng={c:np.array(v) for c,v in ng.items()}; M=list(dict.fromkeys(m for m,_ in R))
Z={}
for k,(a,s,h) in R.items():
    o=np.argsort(-np.array(s),kind='stable'); Z[k]=(np.array(a)[o],np.array(h,float)[o])
GR=np.array([k/100 for k in range(101)])
def AP(m,c,w):
    N=float(w@ng[c])
    if N==0: return np.nan
    a,h=Z[m,c]
    if not len(a): return 0.
    x=w[a]; tp=np.cumsum(x*h); al=np.cumsum(x); r=tp/N; p=np.divide(tp,al,out=np.zeros_like(tp),where=al>0)
    p=np.maximum.accumulate(p[::-1])[::-1]; j=np.searchsorted(r,GR)
    return float(np.where(j<len(p),p[np.minimum(j,len(p)-1)],0).mean())
one=np.ones(n); E={m:np.array([AP(m,c,one) for c in C]) for m in M}
rng=np.random.default_rng(20261130); BS={m:np.zeros((BN,len(C))) for m in M}
import multiprocessing as mp,os
def chunk(a):
    k,K=a; r=np.random.default_rng(20261130); o=[]
    for b in range(BN):
        ix=r.integers(0,n,n)
        if b%K!=k: continue
        w=np.bincount(ix,minlength=n).astype(float); o.append((b,[[AP(m,c,w) for c in C] for m in M]))
        if k==0 and len(o)%10==1: print('boot',b,flush=True)
    return o
K=int(os.environ.get('NPROC','6')); ctx=mp.get_context('fork')
with ctx.Pool(K) as pool:
    for o in pool.imap_unordered(chunk,[(k,K) for k in range(K)]):
        for b,v in o:
            for m,x in zip(M,v): BS[m][b]=x
def met(x,name): return x[...,C.index(name)] if name in C else x.mean(-1)
pairs=[(m,'original') for m in M if m!='original']+[p for p in(('zerodce_p2','zerodce_p1'),('sci_p2','sci_p1'),('ruas_p2','ruas_p1'),('zerodce_sci','zerodce_p1'),('sci_zerodce','sci_p1')) if p[0] in M]
res=[]
for name in ['mAP50']+C:
    D=np.array([100*(met(E[a],name)-met(E[b],name)) for a,b in pairs]); B=100*np.array([met(BS[a],name)-met(BS[b],name) for a,b in pairs]); good=np.isfinite(B).all(0); B=B[:,good]
    sd=B.std(1,ddof=1); sd[sd==0]=1e-9; q=np.quantile(np.abs((B-D[:,None])/sd[:,None]).max(0),.95)
    for i,(a,b) in enumerate(pairs):
        lo,hi=np.percentile(B[i],[2.5,97.5]); L,H=D[i]-q*sd[i],D[i]+q*sd[i]
        res.append([name,a,b,100*met(E[a],name),100*met(E[b],name),D[i],lo,hi,L,H,'상승' if L>0 else '하락' if H<0 else '차이 불확실'])
csv.writer(open(out+'/결과_AP50_본실험.csv','w',encoding='utf-8-sig')).writerows([['지표','방식','기준','AP50','기준_AP50','차이_pp','CI95_하한','CI95_상한','동시CI95_하한','동시CI95_상한','판정']]+res)
json.dump({'n_images':n,'gt':{c:int(ng[c].sum()) for c in C},'images_with':{c:int((ng[c]>0).sum()) for c in C},'ap':{m:dict(zip(C,E[m].tolist()),mAP50=float(E[m].mean())) for m in M},'tp_fp_at_.25':{f'{m}|{c}':v for (m,c),v in fixed.items()},'mean_luma':{m:float(np.mean(v)) for m,v in luma.items()},'bootstrap':BN},open(out+'/요약.json','w'),ensure_ascii=False,indent=1)
print(n,{c:int(ng[c].sum()) for c in C})
for r in res:
    if r[0] in('mAP50','car','person'): print(f'{r[0]:7s}{r[1]:15s} vs {r[2]:11s} AP {r[3]:.2f} d {r[5]:+.2f} CI[{r[6]:+.2f},{r[7]:+.2f}] sim[{r[8]:+.2f},{r[9]:+.2f}] {r[10]}')
