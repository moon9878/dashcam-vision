import os,sys,json,time
sys.dont_write_bytecode=True
# 사용법: ASSETS=assets.json PILOT_JSON=../excluded.json python measure.py <작업폴더>/out <번호> <프로세스수>
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../../presentation-demo/research-code'))
import numpy as np,cv2,torch
from nightdemo.models import load_assets_config,load_models
from nightdemo.ruas import load_ruas
from pathlib import Path
O=Path(sys.argv[1]);K,NW=int(sys.argv[2]),int(sys.argv[3]); CFG=dict(conf=.001,iou=.7,imgsz=640,device='cpu',torch_threads=2)
A=load_assets_config(os.environ['ASSETS']); m=load_models(A,CFG)
assert all(v['status']=='ok' for v in m['info'].values()),m['info']
E=dict(m['enhancers']); r=load_ruas(A['ruas'],torch); E['ruas']=r[0] if isinstance(r,tuple) else r
det=m['detector']
PILOT={k for k,v in json.load(open(os.environ['PILOT_JSON'])).items() if v=='pilot'}
lut=lambda g:np.rint(255*(np.arange(256)/255.)**g).astype(np.uint8)
def clahe(c):
    def f(b):
        l=cv2.cvtColor(b,cv2.COLOR_BGR2LAB); l[:,:,0]=cv2.createCLAHE(c,(8,8)).apply(l[:,:,0]); return cv2.cvtColor(l,cv2.COLOR_LAB2BGR)
    return f
def sr(b): return cv2.resize(E['realesrgan'](b),(b.shape[1],b.shape[0]),interpolation=cv2.INTER_AREA)
# name:(parent,function)
ME={'original':(None,None),'gamma_05':('original',lambda b:cv2.LUT(b,lut(.5))),'clahe_2':('original',clahe(2.)),
'zerodce_p1':('original',E['zerodce']),'sci_p1':('original',E['sci']),'ruas_p1':('original',E['ruas']),'realesrgan':('original',sr),
'zerodce_p2':('zerodce_p1',E['zerodce']),'sci_p2':('sci_p1',E['sci']),'ruas_p2':('ruas_p1',E['ruas']),
'zerodce_sci':('zerodce_p1',E['sci']),'sci_zerodce':('sci_p1',E['zerodce']),
'gamma_w(1/1.2)':('original',lambda b:cv2.LUT(b,lut(1/1.2))),'clahe_w(1.0)':('original',clahe(1.))}

DD=O.parent/'data'; MAP={'car':'car','truck':'truck','bus':'bus','person':'person','pedestrian':'person','rider':'person','bike':'bicycle','bicycle':'bicycle','motor':'motorcycle','motorcycle':'motorcycle'}
KEEP=set(MAP.values()); names=sorted(json.load(open(O.parent/'night.json'))); out=O/f'part{K}.jsonl'
done={json.loads(l)['name'] for l in open(out)} if out.exists() else set(); ex={}
t0=time.time(); c=0
with open(out,'a') as fo:
    for n in names[K::NW]:
        if n in done: continue
        if n in PILOT: ex[n]='pilot'; continue
        try:
            a=json.load(open(DD/f'{n}.json')); fr=a['frames']
            if len(fr)!=1 or fr[0].get('timestamp')!=10000: ex[n]='frame'; continue
            im=cv2.imread(str(DD/f'{n}.jpg'))
            if im is None: ex[n]='decode'; continue
            h,w=im.shape[:2]; gt=[]; bad=None
            for o in fr[0]['objects']:
                k=MAP.get(o.get('category'))
                if not k: continue
                b=o.get('box2d')
                if not b: bad='nobox'; break
                q=[min(w,max(0,b['x1'])),min(h,max(0,b['y1'])),min(w,max(0,b['x2'])),min(h,max(0,b['y2']))]
                if q[2]<=q[0] or q[3]<=q[1]: bad='zero_area'; break
                gt.append((k,[q[0]*640/w,q[1]*360/h,q[2]*640/w,q[3]*360/h]))
            if bad: ex[n]=bad; continue
        except (OSError,KeyError,ValueError) as e: ex[n]=type(e).__name__; continue
        im=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA); res={}; pred={}
        for k,(p,f) in ME.items():
            res[k]=im if p is None else f(res[p].copy()); assert res[k].shape==im.shape
            pred[k]=[(d['class_name'],d['confidence'],d['xyxy']) for d in det(res[k]) if d['class_name'] in KEEP]
        fo.write(json.dumps({'name':n,'gt':gt,'pred':pred,'luma':{k:float(v.mean()) for k,v in res.items()}})+'\n'); fo.flush(); c+=1
        if c%50==0: print(K,c,'of',len(names[K::NW]),round(time.time()-t0),'s',flush=True)
json.dump(ex,open(O/f'excluded{K}.json','w')); print('done',K,c,ex and len(ex))
