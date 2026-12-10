"""The recovery scanner is read-only and refuses mailbox/symlink escape."""
from __future__ import annotations
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.authority_discovery import scan_candidates

class TestDiscovery(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory(dir='/dev/shm')
        self.root=Path(self.t.name)
        self.project=self.root/'primesauce'
        self.dev=self.project/'models/DEV';self.dev.mkdir(parents=True)
        self.pins={'src/r20l_consistent.py':hashlib.sha256(b'mock-src').hexdigest(),
                   'frozen_src/r20c_core.py':hashlib.sha256(b'mock-core').hexdigest()}
    def tearDown(self):self.t.cleanup()
    def make_valid(self,where):
        for name,data in (('src/r20l_consistent.py',b'mock-src'),('frozen_src/r20c_core.py',b'mock-core')):
            p=where/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    def scan(self,*,max_dirs=100,max_entries=1000,max_depth=6):
        return scan_candidates((self.dev,),project=self.project,pins=self.pins,
                max_dirs=max_dirs,max_entries=max_entries,max_depth=max_depth)
    def test_valid_tree(self):
        root=self.dev/'AUTH';self.make_valid(root)
        r=self.scan();self.assertEqual(r.candidates,(('tree',str(root)),))
        self.assertEqual(r.rejected_candidates,0)
    def test_missing_tree(self):
        self.assertFalse(self.scan().candidates)
    def test_partial_tree_refused(self):
        f=self.dev/'AUTH/src/r20l_consistent.py';f.parent.mkdir(parents=True);f.write_bytes(b'mock-src')
        r=self.scan();self.assertFalse(r.candidates);self.assertEqual(r.rejected_candidates,1)
    def test_wrong_byte_refused(self):
        root=self.dev/'AUTH';self.make_valid(root)
        (root/'frozen_src/r20c_core.py').write_bytes(b'forged')
        self.assertFalse(self.scan().candidates)
    def test_symlinked_file_refused(self):
        root=self.dev/'AUTH';self.make_valid(root)
        item=root/'frozen_src/r20c_core.py';item.unlink();item.symlink_to(root/'src/r20l_consistent.py')
        self.assertFalse(self.scan().candidates)
    def test_symlinked_directory_skipped(self):
        original=self.dev/'AUTH';self.make_valid(original)
        (self.dev/'shortcut').symlink_to(original,target_is_directory=True)
        r=self.scan();self.assertEqual(len(r.candidates),1)
    def test_mailbox_rejected_even_if_missing(self):
        mailbox=self.project/'Downloads/old'
        with self.assertRaises(ValueError):scan_candidates((mailbox,),project=self.project,pins=self.pins)
    def test_outside_project_rejected(self):
        with self.assertRaises(ValueError):scan_candidates((self.root/'foreign',),project=self.project,pins=self.pins)
    def test_relative_root_rejected(self):
        with self.assertRaises(ValueError):scan_candidates((Path('relative'),),project=self.project,pins=self.pins)
    def test_depth_bound_prevents_far_match(self):
        d=self.dev/'a/b/c/d/e/f/g';self.make_valid(d)
        self.assertFalse(self.scan(max_depth=2).candidates)
    def test_scan_budget_reports_truncation(self):
        for i in range(5):(self.dev/f'x{i}').mkdir()
        r=self.scan(max_dirs=1)
        self.assertTrue(r.truncated)
    def test_zero_budget_rejected(self):
        with self.assertRaises(ValueError):self.scan(max_entries=0)
    def test_excessive_budget_rejected(self):
        with self.assertRaises(ValueError):self.scan(max_dirs=20000)
    def test_duplicate_matching_sources_ambiguous(self):
        self.make_valid(self.dev/'one');self.make_valid(self.dev/'two')
        self.assertEqual(len(self.scan().candidates),2)
    def test_archive_hash_pinned(self):
        payload=b'mock_archive'
        p=self.dev/'r20l.zip';p.write_bytes(payload)
        r=scan_candidates((self.dev,),project=self.project,pins=self.pins,
            archive_name='r20l.zip',archive_sha=hashlib.sha256(payload).hexdigest())
        self.assertEqual(r.candidates,(('archive',str(p)),))
        r2=scan_candidates((self.dev,),project=self.project,pins=self.pins,
            archive_name='r20l.zip',archive_sha='0'*64)
        self.assertFalse(r2.candidates)

if __name__=='__main__':unittest.main()
