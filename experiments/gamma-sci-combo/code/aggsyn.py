import os
import json,glob,sys,statistics as st
S=sys.argv[1]; R=os.environ['CV_ROOT']+'/claude-cli_협업/tasks/traditional-demo-39b4df3c/experiment/results/'
fr={};dt={}
for l in open(R+'frames.jsonl'):
    d=json.loads(l); fr[d['clip_id'],d['method'],d['frame_id']]=d
for l in open(R+'detection/frames.jsonl'):
    d=json.loads(l); dt[d['clip_id'],d['method'],d['frame_id']]=len(d['boxes'])
K=['psnr','ssim','lpips','niqe','brisque','mean_luma','cumulative_ms','count']; out={m:{} for m in('gamma_sci','sci_gamma')}; C=[];g=s=n=0;md={}
for f in sorted(glob.glob(S+'/add/syn/*.json')):
    cl=f.split('/')[-1][:-5]; rows=json.load(open(f)); assert len(rows)==60; C.append(rows)
    for r in rows:
        n+=1;g+=r['g_equal'];s+=r['s_equal']
        if 'ctl_sci' in r:
            b=fr[cl,'sci_p1',r['i']]
            for k in K[:5]: md[k]=max(md.get(k,0),abs(r['ctl_sci'][k]-b[k]))
            md['count']=max(md.get('count',0),abs(r['ctl_sci']['count']-dt[cl,'sci_p1',r['i']]))
assert len(C)==14
for m in out:
    for k in K: out[m][k]=st.fmean(st.fmean(r[m][k] for r in c) for c in C)
print('frames',n,'gamma equal',g,'sci equal',s,'ctl max diff',md); M=json.load(open(S+'/repo/presentation-demo/docs/metrics_macro.json'))['macro']
chk={m:st.fmean(st.fmean(dt[c,m,i] for i in range(60)) for c in sorted({a[0] for a in dt})) for m in('original','sci_p1','gamma_05')}
print('count recompute',chk)
for m in('original','gamma_05','sci_p1','sci_p2','sci_zerodce'): print(m,{k:round(v,3) for k,v in M[m].items()})
for m in out: print(m,{k:round(v,3) for k,v in out[m].items()})
for m in out: print(m,'clips better PSNR than sci',sum(st.fmean(r[m]['psnr'] for r in c)>st.fmean(fr[cl,'sci_p1',i]['psnr'] for i in range(60)) for c,cl in zip(C,[f.split('/')[-1][:-5] for f in sorted(glob.glob(S+'/add/syn/*.json'))])))
json.dump(out,open(S+'/add/syn_macro.json','w'),indent=1)
