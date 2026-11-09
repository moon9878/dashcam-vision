import json
import hashlib
import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import cv2

from dashcam_cv.compare import DetectionSettings, compare_frame, iter_comparison
from dashcam_cv.enhancement import EnhancementConfig
from dashcam_cv.evaluation import iou, score_frame, metrics, validate_boxes
from scripts.evaluate_annotations import load_reviewed, evaluate
from test_compare import FakeDetector


class EvaluationTests(unittest.TestCase):
    def test_duplicate_prediction_is_false_positive(self):
        gt=[{'class':'car','xyxy':[0,0,10,10]}]
        pred=[{'class':'car','xyxy':[0,0,10,10],'confidence':.9},
              {'class':'car','xyxy':[0,0,10,10],'confidence':.8},
              {'class':'truck','xyxy':[0,0,10,10],'confidence':.7}]
        result=score_frame(gt,pred)
        self.assertEqual(result['car'],{'tp':1,'fp':1,'fn':0})
        self.assertEqual(result['truck'],{'tp':0,'fp':1,'fn':0})

    def test_missed_and_empty_classes(self):
        result=score_frame([{'class':'person','xyxy':[0,0,10,10]}],[])
        self.assertEqual(result['person']['fn'],1)
        self.assertIsNone(metrics(0,0,0)['recall'])
        self.assertEqual(metrics(0,0,1)['recall'],0)
        self.assertEqual(iou([0,0,10,10],[5,0,15,10]),1/3)

    def test_invalid_and_unreviewed_labels_fail(self):
        for box in ({'class':'car','xyxy':[10,0,0,10]},
                    {'class':'car','xyxy':[0,0,float('nan'),10]}):
            with self.assertRaises(ValueError):
                validate_boxes([box],100,100)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'annotations.json').write_text(json.dumps({'images':[{'reviewed':False}]}))
            with self.assertRaisesRegex(ValueError,'reviewed'):
                load_reviewed(root)
            (root/'annotations.json').write_text(json.dumps({'images':[{'reviewed':True,'annotation_method':'ai_visual_review'}]}))
            with self.assertRaisesRegex(ValueError,'AI reference'):
                load_reviewed(root)

    def test_rotation_is_single_and_uses_processed_ordinal(self):
        frame=np.zeros((48,64,3),np.uint8)
        configs={'original':None,'a':EnhancementConfig(gamma=1),'b':EnhancementConfig(gamma=2)}
        with patch('dashcam_cv.compare.enhance_frame',side_effect=lambda f,c:np.full_like(f,c.gamma)):
            for ordinal,index in enumerate([0,94,188]):
                detector=FakeDetector()
                result=compare_frame(frame,detector,DetectionSettings('fake.pt','cpu'),configs,
                                     index=index,sequence_index=ordinal)
                self.assertEqual(int(detector.seen[0][0,0,0]),ordinal)
                self.assertEqual(list(result.paths),list(configs))
        timed=[(i,float(i),frame) for i in (0,5,10)]
        with patch('dashcam_cv.compare.iter_timed_frames',return_value=iter(timed)), patch('dashcam_cv.compare.compare_frame') as compare:
            list(iter_comparison('unused',None,None,None,configs))
            self.assertEqual([c.kwargs['sequence_index'] for c in compare.call_args_list],[0,1,2])

    def test_reviewed_dataset_reports_known_precision_recall(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'images').mkdir()
            path=root/'images/test.png'
            path.write_bytes(cv2.imencode('.png',np.zeros((48,64,3),np.uint8))[1].tobytes())
            truth={'class':'car','xyxy':[1,1,20,20]}
            item={'id':'test','image':'images/test.png','image_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                  'width':64,'height':48,'reviewed':True,'boxes':[truth],'frame_index':0,'timestamp_ms':0}
            (root/'annotations.json').write_text(json.dumps({'images':[item]}),encoding='utf-8')
            result=SimpleNamespace(input_hash='h',paths={'original':SimpleNamespace(detections=[{**truth,'confidence':.9}],preprocess_ms=0,detect_ms=1)})
            args=argparse.Namespace(dataset=root,paths=['original'],iou=.5,confidence=.25,imgsz=640,model='fake.pt')
            # evaluation logic moved to dashcam_cv.eval_runner (scripts/evaluate_annotations.py is now a thin CLI)
            with patch('dashcam_cv.eval_runner.PretrainedDetector',return_value=FakeDetector()), patch('dashcam_cv.eval_runner.compare_frame',return_value=result):
                evaluate(args)
            report=json.loads(next(root.glob('evaluation_*/evaluation.json')).read_text(encoding='utf-8'))
            row=next(r for r in report['metrics'] if r['class']=='car')
            self.assertEqual((row['tp'],row['fp'],row['fn']),(1,0,0))
            self.assertEqual(row['precision'],1)
            self.assertEqual(row['recall'],1)
