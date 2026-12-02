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
Y=load_models(A,dict(conf=.001,iou=.7,imgsz=640,device='cpu',torch_threads=2))['detector']
g=lambda e:(lambda b:cv2.LUT(b,np.rint(255*(np.arange(256)/255.)**e).astype(np.uint8)))
def cl(v):
    def f(b):
        l=cv2.cvtColor(b,cv2.COLOR_BGR2LAB); l[:,:,0]=cv2.createCLAHE(v,(8,8)).apply(l[:,:,0]); return cv2.cvtColor(l,cv2.COLOR_LAB2BGR)
    return f
ME={'g12':g(1/1.2),'g15':g(1/1.5),'g25':g(1/2.5),'c1':cl(1.),'c4':cl(4.)}
O=Path(sys.argv[1]);K,N=map(int,sys.argv[2:4]); cs=sorted(p.name for p in R.glob('synthetic_*') if p.is_dir())
dd=lambda im:[(d['class_name'],d['confidence'],d['xyxy']) for d in Y(im)]
if K==0: Y(D.read_png(R/cs[0]/'original'/D.frame_name(0)))
for cn in cs[K::N]:
    if (O/f'{cn}.json').exists(): continue
    rows=[]
    for i in range(60):
        f=D.frame_name(i); o=D.read_png(R/cn/'original'/f); ref=D.read_png(R/'references'/cn.split('-')[0]/f)
        r={'i':i,'eq':[bool(np.array_equal(g(.5)(o),D.read_png(T/cn/'gamma_05'/f))),bool(np.array_equal(cl(2.)(o),D.read_png(T/cn/'clahe_lab'/f)))]}
        for k,fn in ME.items():
            im=fn(o); e=D.evaluate_frame(im,ref,c.iqa(),c.lpips()); assert not e['errors'],e['errors']
            r[k]={x:e[x] for x in D.QUALITY}; r[k]['pred']=dd(im)
        if cn.endswith('lowlight'):
            e=D.evaluate_frame(ref,ref,c.iqa(),c.lpips()); r['ref']={x:e[x] for x in('niqe','brisque')}; r['ref']['pred']=dd(ref)
        if i%30==0: e=D.evaluate_frame(g(.5)(o),ref,c.iqa(),c.lpips()); r['ctl']={x:e[x] for x in D.QUALITY}
        rows.append(r)
    json.dump(rows,open(O/f'{cn}.json','w')); print(cn,flush=True)
