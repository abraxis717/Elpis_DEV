import contextlib
import io
import os
import unittest
from unittest.mock import patch
from src.native_qualify import main


class NativeQualificationBoundaryTests(unittest.TestCase):
    def test_no_previous_zip_needed_for_default_preflight(self):
        out=io.StringIO()
        with patch.dict(os.environ,{'ELPIS_R20L_SOURCE_TREE':'','ELPIS_R20L_ARCHIVE':''}),contextlib.redirect_stdout(out):
            main()
        result=out.getvalue()
        self.assertIn('NATIVE_AUTHORITY=NOT_SUPPLIED_NO_STALE_DOWNLOADS_DEPENDENCY',result)
        self.assertIn('TRAINED_POLICY=HOLD_AUTHENTIC_SOURCE_BYTES_REQUIRED',result)
        self.assertIn('PROSPECTIVE_BANK=UNOPENED',result)

    def test_multiple_authority_routes_rejected(self):
        with patch.dict(os.environ,{'ELPIS_R20L_SOURCE_TREE':'/mnt/primesauce/a',
                                     'ELPIS_R20L_ARCHIVE':'/mnt/primesauce/b'}):
            with self.assertRaises(ValueError): main()

if __name__=='__main__':unittest.main()
