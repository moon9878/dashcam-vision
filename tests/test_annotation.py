import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import torch
from dashcam_cv.annotation import suggest_boxes


class ProposalTests(unittest.TestCase):
    def test_targets_coordinates_and_draft(self):
        boxes=SimpleNamespace(cls=torch.tensor([0,1,2,0]),conf=torch.tensor([.9,.8,.7,.6]),
            xyxy=torch.tensor([[-5,2,50,60],[1,1,5,5],[20,20,30,30],[5,5,5,5]],dtype=torch.float32))
        det=SimpleNamespace(model_name='test.pt',model=SimpleNamespace(names={0:'car',1:'traffic light',2:'person'}),
            predict=lambda frame,confidence,imgsz:[SimpleNamespace(boxes=boxes)])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test.png'
            raw=cv2.imencode('.png',np.zeros((48,64,3),np.uint8))[1].tobytes()
            path.write_bytes(raw)
            result=suggest_boxes(path,det,.2,320)
            self.assertFalse(result['reviewed'])
            self.assertEqual([b['class'] for b in result['boxes']],['car','person'])
            self.assertEqual(result['boxes'][0]['xyxy'],[0,2,50,48])
            self.assertEqual(result['proposal_confidence'],.2)
            self.assertEqual(path.read_bytes(),raw)

    def test_zero_predictions_still_need_review(self):
        det=SimpleNamespace(model_name='test.pt',model=SimpleNamespace(names={}),
            predict=lambda frame,confidence,imgsz:[SimpleNamespace(boxes=None)])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test.png'
            path.write_bytes(cv2.imencode('.png',np.zeros((24,24,3),np.uint8))[1].tobytes())
            result=suggest_boxes(path,det)
            self.assertEqual(result['boxes'],[])
            self.assertIs(result['reviewed'],False)
