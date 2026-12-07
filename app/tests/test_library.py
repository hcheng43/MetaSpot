"""Synthetic tests for split membership, saved availability, and per-split seed indices."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from server import index_manifest, Workspace

class LibraryTest(unittest.TestCase):
    def setUp(self):
        self.meta=pd.DataFrame([dict(slide_id=s,split=k,slide_path=s+'.tif',scale=scale,patch_id=f'{s}_{scale}_{i}')
            for s,k in [('normal_001','train'),('normal_002','test'),('tumor_001','test'),('tumor_002','val'),('tumor_003','legacy_test')]
            for scale in ('coarse','fine') for i in range(2 if scale=='fine' else 1)])
        self.expected={'train':1,'test':2,'val':1,'legacy_test':1}

    def test_membership_and_counts(self):
        membership, groups, fine=index_manifest(self.meta,self.expected)
        self.assertEqual(groups['test'],['normal_002','tumor_001'])
        self.assertEqual(membership['tumor_003'],'legacy_test')
        self.assertEqual(fine['tumor_002'],2)
        # Adding a training slide before test slides must not change the test seed index.
        self.assertEqual(groups['test'].index('tumor_001'),1)
        self.assertNotEqual(sorted(membership).index('tumor_001'),1)

    def test_duplicate_or_cross_split_rejected(self):
        with self.assertRaises(RuntimeError): index_manifest(pd.concat([self.meta,self.meta.iloc[:1]]),self.expected)
        row=self.meta.iloc[:1].assign(split='test',patch_id='new-id')
        with self.assertRaises(RuntimeError): index_manifest(pd.concat([self.meta,row]),self.expected)

    def test_missing_scale_rejected(self):
        meta=self.meta[~((self.meta.slide_id=='tumor_003')&(self.meta.scale=='coarse'))]
        with self.assertRaises(RuntimeError): index_manifest(meta,self.expected)

    def test_library_and_saved_boundary(self):
        ws=Workspace.__new__(Workspace)
        ws.slide_splits,ws.split_slides,ws.fine_counts=index_manifest(self.meta,self.expected)
        ws.slides=sorted(ws.slide_splits);ws.test_slides=ws.split_slides['test']
        ws.paths={s:Path(s+'.tif') for s in ws.slides}
        ws.saved_artifacts={'test':None,'val':None};ws.gpu='synthetic-test';ws.fingerprint='unit-test'
        lib=ws.library(); self.assertEqual(lib['split_counts'],self.expected)
        self.assertEqual(lib['default_slide'],'normal_002')
        self.assertEqual({s['id'] for s in lib['slides'] if s['saved_available']},{'normal_002','tumor_001','tumor_002'})
        with self.assertRaisesRegex(ValueError,'No saved review queue'): ws.saved('normal_001','greedy',.5,.05)
        with self.assertRaisesRegex(ValueError,'No saved review queue'): ws.saved('tumor_003','greedy',.5,.05)
        with self.assertRaises(ValueError): ws.validate('unknown','greedy',.5,.05)

if __name__=='__main__': unittest.main()
