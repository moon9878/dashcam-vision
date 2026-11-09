"""Evaluate reviewed boxes only, using fixed confidence and IoU thresholds (not mAP)."""
import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from dashcam_cv.compare import compare_frame, DetectionSettings, preprocessors
from dashcam_cv.detector import PretrainedDetector
from dashcam_cv.evaluation import TARGET_CLASSES, validate_boxes, score_frame, metrics


def load_reviewed(dataset,allow_ai=False):
    data=json.loads((dataset/'annotations.json').read_text(encoding='utf-8'))
    if not data['images'] or any(i.get('reviewed') is not True for i in data['images']):
        raise ValueError('All frames must be explicitly reviewed before accuracy evaluation')
    if not allow_ai and any(i.get('annotation_method')=='ai_visual_review' for i in data['images']):
        raise ValueError('AI reference labels require human confirmation or explicit --allow-ai-reference; results are preliminary')
    for item in data['images']:
        path=(dataset/item['image']).resolve()
        if path.parent != (dataset/'images').resolve():
            raise ValueError('Image outside dataset')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['image_sha256']:
            raise ValueError('Image hash mismatch')
        validate_boxes(item['boxes'],item['width'],item['height'])
    return data


def evaluate(args):
    data=load_reviewed(args.dataset,getattr(args,'allow_ai_reference',False))  # fail before loading/downloading model
    configs=preprocessors(args.paths)
    if not 0 < args.iou <= 1 or not 0 < args.confidence < 1:
        raise ValueError('Invalid IoU or confidence threshold')
    detector=PretrainedDetector(args.model)
    settings=DetectionSettings.from_detector(detector,args.imgsz,args.confidence)
    totals={n:{c:[0,0,0] for c in TARGET_CLASSES} for n in configs}
    records=[]
    warmed=set()
    for sequence,item in enumerate(data['images']):
        frame=cv2.imdecode(np.fromfile(args.dataset/item['image'],np.uint8),cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2]!=(item['height'],item['width']):
            raise ValueError('Invalid image shape')
        geometry=frame.shape
        if geometry not in warmed:
            compare_frame(frame,detector,settings,configs)
            warmed.add(geometry)
        fc=compare_frame(frame,detector,settings,configs,index=item['frame_index'],
            timestamp_ms=item['timestamp_ms'],sequence_index=sequence)
        for name,result in fc.paths.items():
            scores=score_frame(item['boxes'],result.detections,args.iou)
            for c,s in scores.items():
                for j,key in enumerate(('tp','fp','fn')):
                    totals[name][c][j]+=s[key]
            records.append({'image_id':item['id'],'path':name,'scores':scores,
                            'predictions':result.detections,'preprocess_ms':result.preprocess_ms,
                            'predict_ms':result.detect_ms})
        print(f"{sequence+1}/{len(data['images'])}: {item['id']}",flush=True)
    out=args.dataset/('evaluation_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(exist_ok=False)
    rows=[]
    for name,classes in totals.items():
        for c,values in classes.items():
            rows.append({'path':name,'class':c,**metrics(*values)})
        rows.append({'path':name,'class':'all_micro',**metrics(*(sum(v[j] for v in classes.values()) for j in range(3)))})
    with (out/'metrics.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/'evaluation.json').open('x',encoding='utf-8') as f:
        json.dump({'note':'Fixed-threshold precision/recall/F1, not mAP. Small related-frame evaluation set, not independent generalization evidence.',
                   'reference_warning':'Includes AI-visual-review reference labels; not independently human-verified ground truth' if any(i.get('annotation_method')=='ai_visual_review' for i in data['images']) else None,
                   'reference_methods':{method:sum(i.get('annotation_method','manual_review')==method for i in data['images']) for method in set(i.get('annotation_method','manual_review') for i in data['images'])},
                   'settings':asdict(settings),'iou':args.iou,
                   'annotations_sha256':hashlib.sha256((args.dataset/'annotations.json').read_bytes()).hexdigest(),
                   'enhancement_configs':{n:asdict(c) if c else None for n,c in configs.items()},
                   'metrics':rows,'frames':records},f,ensure_ascii=False,indent=2)
    print(f'Saved {out}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=Path('data/output/evaluation_40'))
    p.add_argument('--paths',nargs='+',default=['original','balanced','night','fast_balanced','fast_night'])
    p.add_argument('--model',default='yolo11n.pt')
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--confidence',type=float,default=.25)
    p.add_argument('--iou',type=float,default=.5)
    p.add_argument('--allow-ai-reference',action='store_true',help='Explicitly allow AI-reviewed reference labels; produces preliminary results only')
    a=p.parse_args()
    try:
        evaluate(a)
    except (ValueError,OSError) as exc:
        p.exit(1,f'Evaluation stopped: {exc}\n')
