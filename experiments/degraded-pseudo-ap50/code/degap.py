import os
import sys,json,glob
sys.dont_write_bytecode=True
from pathlib import Path
X=Path(os.environ['CV_ROOT'],'claude-cli_협업','tasks','degradation-chains-a082057d'); sys.path.insert(0,str(X))
T=X.parent/'traditional-demo-39b4df3c/experiment/results'; R=X/'experiment/results'
import numpy as np,cv2
from nightdemo import degradation_experiment as D
from nightdemo.models import load_assets_config,load_models
A=load_assets_config(str(X/'runtime/assets.json')); m=load_models(A,dict(conf=.001,iou=.7,imgsz=640,device='cpu',torch_threads=2))
sci=m['enhancers']['sci']; Y=m['detector']; lut=np.rint(255*(np.arange(256)/255.)**.5).astype(np.uint8)
O=Path(sys.argv[1]);K,N=map(int,sys.argv[2:4]); clips=sorted(p.name for p in R.glob('synthetic_*') if p.is_dir())
MS=['original','zerodce_p1','zerodce_p2','sci_p1','sci_p2','ruas_p1','ruas_p2','realesrgan_aux','zerodce_sci','sci_zerodce']
if K==0: Y(D.read_png(R/clips[0]/'original'/D.frame_name(0)))
dd=lambda im:[(d['class_name'],d['confidence'],d['xyxy']) for d in Y(im)]
for cl in clips[K::N]:
    if (O/f'{cl}.json').exists(): continue
    rows=[]
    for i in range(60):
        f=D.frame_name(i); im={k:D.read_png(R/cl/k/f) for k in MS}
        for k in('gamma_05','clahe_lab'): im[k]=D.read_png(T/cl/k/f)
        im['reference']=D.read_png(R/'references'/cl.split('-')[0]/f)
        eq=[bool(np.array_equal(cv2.LUT(im['original'],lut),im['gamma_05'])),bool(np.array_equal(sci(im['original'].copy()),im['sci_p1']))]
        im['gamma_sci']=sci(im['gamma_05'].copy()); im['sci_gamma']=cv2.LUT(im['sci_p1'],lut)
        rows.append({'i':i,'eq':eq,'pred':{k:dd(v) for k,v in im.items()}})
    json.dump(rows,open(O/f'{cl}.json','w')); print(cl,flush=True)
