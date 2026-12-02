import sys,json,os
sys.dont_write_bytecode=True
from pathlib import Path
X=Path(os.environ['CV_ROOT'],'claude-cli_협업','tasks','degradation-chains-a082057d'); sys.path.insert(0,str(X))
T=X.parent/'traditional-demo-39b4df3c/experiment/results'; R=X/'experiment/results'
import numpy as np,cv2,time
from nightdemo import degradation_experiment as D, detection_experiment as det
from nightdemo.models import load_assets_config
A=load_assets_config(str(X/'runtime/assets.json')); c=D.Context(A); sci=c.enhancer('sci'); assert c.model_info['sci']['status']=='ok',c.model_info
Y=det.load_yolo_detector(A['yolo']['weights']); lut=np.rint(255*(np.arange(256)/255.)**.5).astype(np.uint8); gam=lambda b:cv2.LUT(b,lut)
O=Path(sys.argv[1]); K,N=int(sys.argv[2]),int(sys.argv[3]); clips=sorted(p.name for p in R.glob('synthetic_*') if p.is_dir())
def ms(f,x): t=time.perf_counter(); y=f(x); return y,(time.perf_counter()-t)*1e3
sci(D.read_png(R/clips[0]/'original'/D.frame_name(0)))
for cl in clips[K::N]:
    if (O/f'{cl}.json').exists(): continue
    rows=[]
    for i in range(60):
        f=D.frame_name(i); o=D.read_png(R/cl/'original'/f); g0=D.read_png(T/cl/'gamma_05'/f); s0=D.read_png(R/cl/'sci_p1'/f); ref=D.read_png(R/cl.split('-')[0]/f) if 0 else D.read_png(R/'references'/cl.split('-')[0]/f)
        g,tg=ms(gam,o); s,ts=ms(sci,o.copy()); r={'i':i,'g_equal':bool(np.array_equal(g,g0)),'s_equal':bool(np.array_equal(s,s0))}
        gs,t1=ms(sci,g0.copy()); sg,t2=ms(gam,s0)
        for k,im,t in(('gamma_sci',gs,tg+t1),('sci_gamma',sg,ts+t2)):
            e=D.evaluate_frame(im,ref,c.iqa(),c.lpips()); assert not e['errors'],e['errors']
            r[k]={x:e[x] for x in D.QUALITY+D.DIAGNOSTICS}; r[k].update(cumulative_ms=t,count=len(Y(im)))
            if cl=='synthetic_day11-lowlight' and i==30: cv2.imwrite(str(O/f'{k}.png'),im)
        if i%30==0: e=D.evaluate_frame(s0,ref,c.iqa(),c.lpips()); r['ctl_sci']={x:e[x] for x in D.QUALITY}; r['ctl_sci']['count']=len(Y(s0))
        rows.append(r)
    json.dump(rows,open(O/f'{cl}.json','w')); print(cl,flush=True)
