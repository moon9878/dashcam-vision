import os
import json,glob,sys
S=sys.argv[1];x=json.load(open(S+'/add/xcheck.json'));z=json.load(open(S+'/add/res/요약.json'))
print('xcheck',max(abs(x[m][c]-z['ap'][m][c]) for m in x for c in x[m]),sum(map(len,x.values())))
R={};
for f in glob.glob(S+'/add/ap/part*.jsonl'):
    for l in open(f): d=json.loads(l);R[d['name']]=d
eq=dict.fromkeys(('original','gamma_05','sci_p1'),0);n=0
for f in glob.glob(S+'/full/out/part*.jsonl'):
    for l in open(f):
        d=json.loads(l)
        if d['name'] in R:
            n+=1
            for m in eq: eq[m]+=d['pred'][m]==R[d['name']]['pred'][m]
print('control preds equal of',n,eq)
def cnt(p):
    z=json.load(open(p));n=z['n_images'];o={}
    for k,(t,f) in z['tp_fp_at_.25'].items():
        m,c=k.split('|');a=o.setdefault(m,dict(tp=0,fp=0,car_tp=0,car_fp=0));a['tp']+=t;a['fp']+=f
        if c=='car':a['car_tp'],a['car_fp']=t,f
    g=sum(z['gt'].values())
    for m,a in o.items(): a.update(n=n,count=a['tp']+a['fp'],per=(a['tp']+a['fp'])/n,prec=a['tp']/(a['tp']+a['fp']),rec=a['tp']/g,gt=g)
    return o
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','bdd100k-night-ap50','summary.json')
out={'full':cnt(B),'add':cnt(S+'/add/res/요약.json')};json.dump(out,open(S+'/add/counts.json','w'),indent=1)
for k,o in out.items():
    print(k)
    for m,a in o.items(): print(' ',m,a['count'],round(a['per'],2),'TP',a['tp'],'FP',a['fp'],'P',round(a['prec'],3),'R',round(a['rec'],3),'car',a['car_tp'],a['car_fp'])
print(z['gt'],z['mean_luma'],{m:round(100*v['car'],1) for m,v in z['ap'].items()})
