"""Synthetic unit test fixtures only; not used by server or UI."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import numpy as np
from review_engine import select_live, rank_windows

class EngineTest(unittest.TestCase):
    def test_selection(self):
        g=pd.DataFrame(dict(patch_id=list('abcdef'),has_coarse_parent=[True]*5+[False],coarse_score=[.9,.8,.7,.6,.5,np.nan]))
        a=select_live(g,'greedy',.5,3)
        self.assertEqual(list(a.patch_id),list('abc'))
        for strategy in ['greedy','hybrid','random']:
            a=select_live(g,strategy,.5,3)
            b=select_live(g.sample(frac=1,random_state=7),strategy,.5,3)
            self.assertEqual(len(a),3)
            self.assertEqual(list(a.patch_id),list(b.patch_id))
        self.assertEqual(len(select_live(g,'exhaustive',1,3)),6)
    def test_budget_prefix(self):
        rows=pd.DataFrame(dict(patch_id=['a','b','c'],x=[0,0,2],y=[0,0,0],patch_size=[2,2,2],downsample=[1,1,1],tumor_score=[.9,.8,.7],selection_reason=['guided']*3))
        q,area=rank_windows(rows,np.ones((4,4),bool),1,.25)
        self.assertEqual([r['patch_id'] for r in q],['a','b'])
        self.assertEqual([r['cumulative_tissue_pixels'] for r in q],[4,4])
        self.assertEqual(area,.25)
    def test_stop_not_skip_and_ties(self):
        rows=pd.DataFrame(dict(patch_id=['b','a','c'],x=[2,0,3],y=[0,0,3],patch_size=[2,2,1],downsample=[1,1,1],tumor_score=[.9,.9,.8],selection_reason=['guided']*3))
        q,area=rank_windows(rows,np.ones((4,4),bool),1,.30)
        self.assertEqual([r['patch_id'] for r in q],['a'])
        self.assertEqual(area,.25)

if __name__=='__main__': unittest.main()
