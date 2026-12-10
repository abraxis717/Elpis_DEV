import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED
from src import source_probe as sp


class ParentProbeTests(unittest.TestCase):
    def _parent(self, *, skip=None, extra=None):
        stream = BytesIO()
        with ZipFile(stream,'w',ZIP_DEFLATED) as z:
            for key in sp.TARGETS:
                if key != skip:
                    z.writestr(key,'def frozen_function(a, b):\n    return a + b\n')
            if extra:
                z.writestr(extra[0],extra[1])
        return stream.getvalue()
    def test_exact_authenticity_required(self):
        raw=self._parent()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'parent.zip';p.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,'SHA mismatch'):
                sp.inspect_parent(str(p))
    def test_valid_frozen_symbol_scan(self):
        raw=self._parent()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'parent.zip';p.write_bytes(raw)
            with patch.object(sp,'PARENT_SHA',hashlib.sha256(raw).hexdigest()):
                r=sp.inspect_parent(str(p))
            self.assertEqual(len(r['source']),len(sp.TARGETS))
            self.assertEqual(r['source'][sp.TARGETS[0]]['symbols'][0]['args'],['a','b'])
    def test_missing_parent_module_rejected(self):
        raw=self._parent(skip=sp.TARGETS[-1])
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'parent.zip';p.write_bytes(raw)
            with patch.object(sp,'PARENT_SHA',hashlib.sha256(raw).hexdigest()):
                with self.assertRaisesRegex(ValueError,'missing frozen source'):
                    sp.inspect_parent(str(p))
    def test_parent_path_traversal_rejected(self):
        raw=self._parent(extra=('../escape.py','pass'))
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'parent.zip';p.write_bytes(raw)
            with patch.object(sp,'PARENT_SHA',hashlib.sha256(raw).hexdigest()):
                with self.assertRaisesRegex(ValueError,'unsafe parent archive path'):
                    sp.inspect_parent(str(p))
    def test_corrupt_python_rejected(self):
        stream=BytesIO()
        with ZipFile(stream,'w',ZIP_DEFLATED) as z:
            for name in sp.TARGETS: z.writestr(name,'def broken(:\n')
        raw=stream.getvalue()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'parent.zip';p.write_bytes(raw)
            with patch.object(sp,'PARENT_SHA',hashlib.sha256(raw).hexdigest()):
                with self.assertRaises(SyntaxError):
                    sp.inspect_parent(str(p))

if __name__=='__main__': unittest.main()
