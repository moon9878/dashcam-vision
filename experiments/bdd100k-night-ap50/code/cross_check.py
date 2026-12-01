import os,sys,json,glob
from multiprocessing import Pool
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../../presentation-demo/research-code'))
from nightdemo import metrics as MT
src,out=sys.argv[1:3]; C=['car','person','truck','bus','bicycle','motorcycle']
def run(m):
    g,p=[],[]
    for f in sorted(glob.glob(src+'/part*.jsonl')):
        for l in open(f):
            d=json.loads(l); g.append(d['gt']); p.append(d['pred'][m])
    return m,{c:MT.average_precision(g,p,c,.5) for c in C}
if __name__=='__main__':
    ms=list(json.loads(open(src+'/part0.jsonl').readline())['pred'])
    with Pool(3) as P: r=dict(P.imap_unordered(run,ms,chunksize=1))
    json.dump(r,open(out,'w'),indent=1); print('done',len(r))
