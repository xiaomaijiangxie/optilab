import unittest
from src.agent.registry import ALL_TOOL_IDS
from src.agent.router import route
from src.agent.intent import recognize_intent
from unittest.mock import patch
class RoutingSafetyTests(unittest.TestCase):
 def test_unknown_full_scan_pauses(self):
  result=route({'intents':ALL_TOOL_IDS}, {'features':[],'confidence':0})
  self.assertEqual(result['tools'],[])
  self.assertEqual(set(result['blocked_tools']),set(ALL_TOOL_IDS))
 def test_color_full_scan_never_selects_gray_or_distortion(self):
  result=route({'intents':ALL_TOOL_IDS}, {'features':['colorchecker'],'confidence':0.9})
  self.assertEqual(set(result['tools']),{'color','white_balance'})
 def test_full_scan_does_not_wait_for_llm(self):
  with patch('src.agent.intent._llm_match',side_effect=AssertionError('unnecessary')):
   result=recognize_intent('全面检测',use_llm=True)
  self.assertEqual(result['intents'],ALL_TOOL_IDS)
 def test_high_confidence_conflict_pauses(self):
  result=route({'intents':['distortion']},{'features':['colorchecker'],'confidence':0.75})
  self.assertEqual(result['tools'],[])
  self.assertEqual(result['blocked_tools'],['distortion'])
  self.assertIn('不匹配',result['warnings'][0])
if __name__=='__main__': unittest.main()
