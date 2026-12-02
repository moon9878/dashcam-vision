import sys,json,glob,csv,os,statistics as st
sys.dont_write_bytecode=True
import numpy as np
S,O=sys.argv[1:3]; B=os.environ['CV_ROOT']+'/claude-cli_협업/tasks/'
sys.path.insert(0,B+'degradation-chains-a082057d'); from nightdemo import metrics as MT
C=['car','person','motorcycle']; J={}
for f in sorted(glob.glob(S+'/deg/*.json')):
    r=json.load(open(f)); assert [x['i'] for x in r]==list(range(60)); J[os.path.basename(f)[:-5]]=r
assert len(J)==14; DG=sorted({c.split('-')[1] for c in J}); MM=list(J[next(iter(J))][0]['pred'])
def iou(b,G):
    w=np.clip(np.minimum(G[:,2],b[2])-np.maximum(G[:,0],b[0]),0,None)*np.clip(np.minimum(G[:,3],b[3])-np.maximum(G[:,1],b[1]),0,None)
    return w/((G[:,2]-G[:,0])*(G[:,3]-G[:,1])+(b[2]-b[0])*(b[3]-b[1])-w)
def AP(G,Q,c):
    L=[];n=0
    for g,q in zip(G,Q):
        a=np.array([b for k,b in g if k==c],float).reshape(-1,4);u=np.zeros(len(a),bool);n+=len(a)
        for s,b in sorted([(s,b) for k,s,b in q if k==c],key=lambda t:-t[0]):
            h=0
            if len(a):
                v=iou(b,a);v[u]=-1;j=v.argmax()
                if v[j]>=.5:u[j]=True;h=1
            L.append((s,h))
    if not L:return 0.,0,sum(1 for _ in()),n
    L.sort(key=lambda t:-t[0]);h=np.array([x[1] for x in L],float);tp=np.cumsum(h);r=tp/n;p=np.maximum.accumulate((tp/np.arange(1,len(h)+1))[::-1])[::-1]
    j=np.searchsorted(r,np.arange(101)/100);k=[x[1] for x in L if x[0]>=.25]
    return float(np.where(j<len(p),p[np.minimum(j,len(p)-1)],0).mean()),sum(k),len(k)-sum(k),n
res={m:{} for m in MM};md=0;n=0
for d in DG:
    R=J['synthetic_day11-'+d]+J['synthetic_day12-'+d]; G=[[(k,b) for k,s,b in r['pred']['reference'] if s>=.25 and k in C] for r in R]
    for m in MM:
        Q=[r['pred'][m] for r in R]; o={}; t=fp=g=0
        for c in C:
            a,x,y,z=AP(G,Q,c);o[c]=100*a;t+=x;fp+=y;g+=z
            v=MT.average_precision(G,Q,c,.5); md=max(md,abs(a-v));n+=1
        res[m][d]=dict(o,mAP50=st.fmean(o.values()),tp=t/120,fp=fp/120,gt=g/120)
old={}
for l in open(B+'traditional-demo-39b4df3c/experiment/results/detection/frames.jsonl'):
    x=json.loads(l); old[x['clip_id'],x['method'],x['frame_id']]=sorted((b['class_name'],round(b['confidence'],4),*[round(v,2) for v in b['xyxy']]) for b in x['boxes'])
e=t=0; ec=0;bad={}
for cl,rs in J.items():
    for r in rs:
        for m,q in r['pred'].items():
            if (cl,m,r['i']) in old:
                a=sorted((k,round(s,4),*[round(v,2) for v in b]) for k,s,b in q if s>=.25);t+=1;e+=a==old[cl,m,r['i']];ec+=len(a)==len(old[cl,m,r['i']])
ver=dict(ap_compared=n,ap_max_diff=md,det_frames=t,det_equal=e,det_count_equal=ec,gamma_equal=sum(r['eq'][0] for q in J.values() for r in q),sci_equal=sum(r['eq'][1] for q in J.values() for r in q),frames=840)
mac={m:{k:st.fmean(res[m][d][k] for d in DG) for k in C+['mAP50','tp','fp','gt']}|{'up':sum(res[m][d]['mAP50']>res['original'][d]['mAP50'] for d in DG)} for m in MM}
for a,b in(('gamma_sci','sci_p1'),('sci_gamma','sci_p1'),('sci_gamma','gamma_05'),('sci_p2','sci_p1'),('ruas_p2','ruas_p1'),('zerodce_p2','zerodce_p1')): print(a,'>',b,sum(res[a][d]['mAP50']>res[b][d]['mAP50'] for d in DG))
json.dump(dict(macro=mac,per_degradation=res,verify=ver),open(O+'/결과.json','w'),ensure_ascii=False,indent=1)
w=csv.writer(open(O+'/결과_유사AP50.csv','w',encoding='utf-8-sig'));w.writerow(['훼손','방식']+C+['유사_mAP50','정탐/프레임','오탐/프레임'])
for d in DG:
    for m in MM: w.writerow([d,m]+[res[m][d][k] for k in C+['mAP50','tp','fp']])
print(ver)
for m,v in sorted(mac.items(),key=lambda t:-t[1]['mAP50']): print(f'{m:15s}',{k:round(x,2) for k,x in v.items()})
for m in('original','gamma_05','clahe_lab','sci_p1','sci_gamma'): print(m,{d:round(res[m][d]['mAP50'],1) for d in DG})
