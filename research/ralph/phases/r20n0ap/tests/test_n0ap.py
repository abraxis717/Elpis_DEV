import hashlib
import tempfile
import unittest
from pathlib import Path
from n0ap_native_seam_survey import bounded_survey

class SurveyTests(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory(prefix='ralph_ap_test_',dir='/dev/shm')
        self.root=Path(self.d.name)
    def tearDown(self):self.d.cleanup()
    def survey(self,**kw):return bounded_survey((self.root,),**kw)
    def test_empty_directory(self):
        x=self.survey();self.assertEqual(x['candidates'],[])
    def test_named_candidate(self):
        f=self.root/'r20l_controller.py';f.write_text('def R20L_decide(): return 0\n')
        x=self.survey();self.assertEqual(x['candidates'][0]['sha256'],hashlib.sha256(f.read_bytes()).hexdigest())
    def test_content_marker(self):
        f=self.root/'actor.py';f.write_text('R20L stateful controller\n')
        self.assertEqual(self.survey()['candidates'][0]['path'],str(f))
    def test_absent_marker_not_promoted(self):
        (self.root/'actor.py').write_text('def decide(): pass\n')
        self.assertFalse(self.survey()['candidates'])
    def test_skips_symlinks(self):
        outside=self.root/'outside.txt';outside.write_text('R20L\n')
        (self.root/'link.py').symlink_to(outside)
        x=self.survey();self.assertGreaterEqual(x['counts']['symlinks_skipped'],1)
        self.assertFalse(any('link.py' in c['path'] for c in x['candidates']))
    def test_skips_r20n0_historical_tree(self):
        d=self.root/'R20N0';d.mkdir();(d/'r20l_native.py').write_text('R20L\n')
        self.assertFalse(self.survey()['candidates'])
    def test_candidate_limit(self):
        for i in range(4):(self.root/f'r20l_{i}.py').write_text('R20L\n')
        x=self.survey(max_candidates=2)
        self.assertEqual(len(x['candidates']),2)
        self.assertIn('candidate_cap_reached',x['warnings'])
    def test_file_budget(self):
        for i in range(4):(self.root/f'x{i}.py').write_text('R20L\n')
        x=self.survey(max_files=2)
        self.assertTrue(x['counts']['files']<=3)
        self.assertIn('directory_or_file_cap_reached',x['warnings'])
    def test_read_budget_does_not_forge_evidence(self):
        (self.root/'a.py').write_text('R20L source\n')
        x=self.survey(max_reads=0)
        self.assertFalse(x['candidates'])
        self.assertEqual(x['counts']['text_examined'],0)
    def test_no_authority_claim(self):
        (self.root/'R20L.py').write_text('R20L source\n')
        x=self.survey();self.assertTrue(x['authority_disposition'].startswith('UNVERIFIED_'))
    def test_directory_entry_bound(self):
        for i in range(4100):(self.root/f'item{i}.py').write_text('R20L\n')
        x=self.survey(max_files=5000, max_reads=5000)
        self.assertIn('directory_entry_cap_reached:'+str(self.root),x['warnings'])
        self.assertLessEqual(x['counts']['files'],4096)
    def test_hit_bound(self):
        for i in range(300):(self.root/f'r20l_hit{i}.py').write_text('R20L\n')
        x=self.survey(max_candidates=256)
        self.assertEqual(len(x['candidates']),256)
        self.assertIn('candidate_hit_cap_reached',x['warnings'])
    def test_oversized_is_skipped(self):
        (self.root/'R20L.py').write_bytes(b'x'*512001)
        x=self.survey();self.assertFalse(x['candidates']);self.assertEqual(x['counts']['oversized_skipped'],1)

if __name__=='__main__':unittest.main()
