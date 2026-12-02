import sys,json,glob,os,csv,statistics as st
sys.dont_write_bytecode=True
import numpy as np
S,O=sys.argv[1:3]; B=os.environ['CV_ROOT']+'/claude-cli_협업/tasks/'
src=open(S+'/gen/degagg.py').read(); i=src.index('def iou'); j=src.index('res={m:'); exec(src[i:j])
sys.path.insert(0,B+'degradation-chains-a082057d'); from nightdemo import metrics as MT
C=['car','person','motorcycle']
J={os.path.basename(f)[:-5]:json.load(open(f)) for f in glob.glob(S+'/gz/*.json')}; L={c:json.load(open(f'{S}/deg/{c}.json')) for c in J}
assert len(J)==14 and all([r['i'] for r in v]==list(range(60)) for v in J.values())
Q5=['psnr','ssim','lpips','niqe','brisque']; n3=lambda q:sum(s>=.25 for _,s,_ in q)
out={};det={};md=0
for m in('gamma_zerodce','zerodce_gamma'):
    o={k:st.fmean(st.fmean(r[m][k] for r in v) for v in J.values()) for k in Q5}; o['count']=st.fmean(st.fmean(n3(r[m]['pred']) for r in v) for v in J.values())
    det[m]={}
    for d in sorted({c.split('-')[1] for c in J}):
        cs=[f'synthetic_day{x}-{d}' for x in(11,12)]; G=[[(k,b) for k,s,b in r['pred']['reference'] if s>=.25 and k in C] for c in cs for r in L[c]]; P=[r[m]['pred'] for c in cs for r in J[c]]
        a={};t=fp=0
        for c in C:
            v,x,y,z=AP(G,P,c); a[c]=100*v;t+=x;fp+=y; md=max(md,abs(v-MT.average_precision(G,P,c,.5)))
        det[m][d]=dict(a,mAP50=st.fmean(a.values()),tp=t/120,fp=fp/120)
    for k in C+['mAP50','tp','fp']: o[k]=st.fmean(x[k] for x in det[m].values())
    out[m]=o
fr={}
for l in open(B+'traditional-demo-39b4df3c/experiment/results/frames.jsonl'):
    d=json.loads(l)
    if d['method']=='zerodce_p1': fr[d['clip_id'],d['frame_id']]=d
ctl=max(abs(r['ctl'][k]-fr[c,r['i']][k]) for c,v in J.items() for r in v if 'ctl' in r for k in Q5)
ver=dict(gamma05_equal=sum(r['eq'][0] for v in J.values() for r in v),zerodce_equal=sum(r['eq'][1] for v in J.values() for r in v),frames=840,ctl_max_diff=ctl,ap_max_diff=md,ap_compared=42)
json.dump(dict(macro=out,per_degradation=det,verify=ver),open(O+'/결과.json','w'),ensure_ascii=False,indent=1)
print(ver); [print(m,{k:round(v,3) for k,v in x.items()}) for m,x in out.items()]

for x,y in(('zerodce_gamma','zerodce_p1'),('gamma_zerodce','zerodce_p1')):
  print(x,'PSNR better clips',sum(st.fmean(r[x]['psnr'] for r in J[c])>st.fmean(json.loads(l)['psnr'] for l in open(B+'traditional-demo-39b4df3c/experiment/results/frames.jsonl') if json.loads(l)['method']==y and json.loads(l)['clip_id']==c) for c in J))
