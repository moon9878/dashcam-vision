import os
import sys,json
sys.dont_write_bytecode=True
from pathlib import Path
X=Path(os.environ['CV_ROOT'],'claude-cli_협업','tasks','degradation-chains-a082057d'); sys.path.insert(0,str(X))
T=X.parent/'traditional-demo-39b4df3c/experiment/results'; R=X/'experiment/results'
import numpy as np,cv2
from nightdemo import degradation_experiment as D
from nightdemo.models import load_assets_config,load_models
A=load_assets_config(str(X/'runtime/assets.json')); c=D.Context(A)
m_=load_models(A,dict(conf=.001,iou=.7,imgsz=640,device='cpu',torch_threads=2)); Y=m_['detector']; Z=m_['enhancers']['zerodce']
g=lambda e:(lambda b:cv2.LUT(b,np.rint(255*(np.arange(256)/255.)**e).astype(np.uint8)))
def cl(v):
    def f(b):
        l=cv2.cvtColor(b,cv2.COLOR_BGR2LAB); l[:,:,0]=cv2.createCLAHE(v,(8,8)).apply(l[:,:,0]); return cv2.cvtColor(l,cv2.COLOR_LAB2BGR)
    return f
ME={'gamma_zerodce':0,'zerodce_gamma':0}
O=Path(sys.argv[1]);K,N=map(int,sys.argv[2:4]); cs=sorted(p.name for p in R.glob('synthetic_*') if p.is_dir())
dd=lambda im:[(d['class_name'],d['confidence'],d['xyxy']) for d in Y(im)]
if K==0: Y(D.read_png(R/cs[0]/'original'/D.frame_name(0)))
for cn in cs[K::N]:
    if (O/f'{cn}.json').exists(): continue
    rows=[]
    for i in range(60):
        f=D.frame_name(i); o=D.read_png(R/cn/'original'/f); ref=D.read_png(R/'references'/cn.split('-')[0]/f)
        g0=D.read_png(T/cn/'gamma_05'/f); z0=D.read_png(R/cn/'zerodce_p1'/f); r={'i':i,'eq':[bool(np.array_equal(g(.5)(o),g0)),bool(np.array_equal(Z(o.copy()),z0))]}; IM={'gamma_zerodce':Z(g0.copy()),'zerodce_gamma':g(.5)(z0)}
        for k,fn in ME.items():
            im=IM[k]; e=D.evaluate_frame(im,ref,c.iqa(),c.lpips()); assert not e['errors'],e['errors']
            r[k]={x:e[x] for x in D.QUALITY}; r[k]['pred']=dd(im)
            if cn=='synthetic_day11-lowlight' and i==30: cv2.imwrite(str(O/f'{k}.png'),im)
        if i%30==0: e=D.evaluate_frame(z0,ref,c.iqa(),c.lpips()); r['ctl']={x:e[x] for x in D.QUALITY}
        rows.append(r)
    json.dump(rows,open(O/f'{cn}.json','w')); print(cn,flush=True)
