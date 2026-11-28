"""Task lifecycle tests use deterministic tool doubles, never cloud API calls."""
import io
import time
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from server import app
from src.agent import tasks

class TaskTests(unittest.TestCase):
    def setUp(self):
        self.client=app.test_client()
    def picture(self):
        b=io.BytesIO(); Image.fromarray(np.zeros((32,32,3),dtype=np.uint8)).save(b,format='PNG'); b.seek(0); return b
    def wait(self,id):
        for _ in range(100):
            t=self.client.get('/api/tasks/'+id).get_json()
            if t['status']!='running':return t
            time.sleep(.02)
        self.fail('task did not finish')
    def data(self,**kw):
        return dict(prompt='测清晰度',tools='sfr',use_llm='false',use_vlm='false',**kw)
    def test_no_image_then_resume(self):
        t=self.client.post('/api/tasks',data=self.data()).get_json(); id=t['session_id']
        self.assertEqual(self.wait(id)['status'],'waiting_input')
        good={'results':{'sfr':{'success':True,'metrics':{'rois_valid':1,'mtf50_lum':.2},'plots':{}}},'errors':{}}
        with patch.object(tasks,'detect_image_type',return_value={'features':[]}),patch.object(tasks,'run_analysis',return_value=good):
            self.client.post('/api/tasks/'+id+'/resume',data=self.data(images=(self.picture(),'test.png')))
            t=self.wait(id)
        self.assertEqual(t['status'],'completed');self.assertEqual(t['completed'],['sfr'])
        self.assertEqual(self.client.get('/api/export/'+id).status_code,200)
    def test_failure_retries_and_asks(self):
        bad={'results':{'sfr':{'success':False,'metrics':{'rois_valid':0},'message':'no edge'}},'errors':{}}
        with patch.object(tasks,'recognize_intent',return_value={'intents':['sfr']}),patch.object(tasks,'detect_image_type',return_value={'features':[]}),patch.object(tasks,'run_analysis',return_value=bad) as tool:
            t=self.client.post('/api/tasks',data=self.data(images=(self.picture(),'test.png'))).get_json();t=self.wait(t['session_id'])
            self.assertEqual(tool.call_count,2)
        self.assertEqual(t['status'],'waiting_input'); self.assertIn('斜边',t['question']);self.assertEqual(t['completed'],[])
    def test_calibration_resume_retains_all_images(self):
        good={'results':{'calibrate':{'success':True,'metrics':{'rms_error':.12,'used_images':3,'fx':1000,'fy':1000},'plots':{}}},'errors':{}}
        with patch.object(tasks,'recognize_intent',return_value={'intents':['calibrate']}),patch.object(tasks,'detect_image_type',return_value={'features':['chessboard'],'confidence':1}),patch.object(tasks,'run_analysis',return_value=good) as tool:
            first=dict(prompt='相机标定',tools='calibrate',use_llm='false',use_vlm='false',images=(self.picture(),'first.png'))
            t=self.client.post('/api/tasks',data=first).get_json();task_id=t['session_id'];t=self.wait(task_id)
            self.assertEqual(t['status'],'waiting_input')
            more=dict(prompt='继续',tools='calibrate',use_llm='false',use_vlm='false',images=[(self.picture(),'second.png'),(self.picture(),'third.png')])
            self.client.post('/api/tasks/'+task_id+'/resume',data=more);t=self.wait(task_id)
        self.assertEqual(t['status'],'completed')
        self.assertEqual(len(tool.call_args.kwargs['extra_images']),3)
        self.assertTrue(any('当前任务共 3 张' in item['text'] for item in t['events']))
    def test_success_without_metrics_is_not_complete(self):
        self.assertFalse(tasks.checked('sfr',{'success':True,'metrics':{}}))
    def test_conflicting_image_pauses_and_replacement_is_used(self):
        first_type={'features':['colorchecker'],'confidence':0.9}
        second_type={'features':['grid_pattern'],'confidence':0.9}
        good={'results':{'distortion':{'success':True,'metrics':{'k1':0,'smia_tv_pct':0,'reprojection_rms':1,'n_points':100,'n_horizontal_lines':10,'n_vertical_lines':10},'plots':{}}},'errors':{}}
        with patch.object(tasks,'recognize_intent',return_value={'intents':['distortion']}), patch.object(tasks,'detect_image_type',side_effect=[first_type,second_type]), patch.object(tasks,'run_analysis',return_value=good) as tool:
            data=dict(prompt='测畸变',use_llm='false',use_vlm='false',images=(self.picture(),'first.png'))
            t=self.client.post('/api/tasks',data=data).get_json(); task_id=t['session_id']; t=self.wait(task_id)
            self.assertEqual(t['status'],'waiting_input'); self.assertIn('不匹配',t['question'])
            tool.assert_not_called()
            self.client.post('/api/tasks/'+task_id+'/resume',data=dict(prompt='继续',use_llm='false',use_vlm='false',images=(self.picture(),'replacement.png')))
            t=self.wait(task_id)
        self.assertEqual(t['status'],'completed')
        self.assertEqual(len(tasks.TASKS[task_id]['files']),1)
        self.assertTrue(tasks.TASKS[task_id]['files'][0].endswith('replacement.png'))
    def test_report_uses_llm_when_enabled(self):
        good={'results':{'sfr':{'success':True,'metrics':{'rois_valid':1,'mtf50_lum':.2},'plots':{}}},'errors':{}}
        with patch.object(tasks,'recognize_intent',return_value={'intents':['sfr']}),patch.object(tasks,'detect_image_type',return_value={'features':[]}),patch.object(tasks,'run_analysis',return_value=good),patch.object(tasks,'decide',return_value=('sfr','test plan','local')),patch.object(tasks,'is_llm_available',return_value=True),patch.object(tasks,'generate_report_with_metadata',return_value=('# AI report','llm','')) as report:
            t=self.client.post('/api/tasks',data=dict(prompt='测清晰度',tools='sfr',use_llm='true',use_vlm='false',images=(self.picture(),'test.png'))).get_json();t=self.wait(t['session_id'])
        report.assert_called_once()
        self.assertEqual(t['report_method'],'llm');self.assertEqual(t['report_md'],'# AI report')
    def test_invalid_tool_rejected(self):
        self.assertEqual(self.client.post('/api/tasks',data={'tools':'not-a-tool'}).status_code,400)
    def test_cancel_waiting_task(self):
        t=self.client.post('/api/tasks',data=self.data()).get_json();id=t['session_id'];self.wait(id)
        self.assertEqual(self.client.post('/api/tasks/'+id+'/cancel').get_json()['status'],'cancelled')

if __name__=='__main__':unittest.main()
