import hashlib
from pathlib import Path
import os
import tempfile
import unittest

from unittest.mock import patch
from src import pinned_source_tree as tree
from src.pinned_source_tree import read_verified_tree


class PinnedTreeTests(unittest.TestCase):
    def test_refuse_nonexistent_tree(self):
        with self.assertRaises(FileNotFoundError):
            read_verified_tree('/mnt/primesauce/does_not_exist_953c41ac')

    def test_refuse_downloads_root(self):
        with self.assertRaises((FileNotFoundError,ValueError)):
            read_verified_tree('/mnt/primesauce/Downloads',pins={})

    def test_refuse_relative_root(self):
        with self.assertRaises(ValueError):read_verified_tree('relative',pins={})

    def test_refuse_outside_project(self):
        # Must reject by authorization, irrespective of whether /mnt/data exists.
        with self.assertRaisesRegex(ValueError, 'under /mnt/primesauce'):
            read_verified_tree('/mnt/data', pins={})

    def test_missing_outside_project_still_valueerror(self):
        # Reproduces Ouroboros where /mnt/data is absent.
        with self.assertRaisesRegex(ValueError, 'under /mnt/primesauce'):
            read_verified_tree('/mnt/does_not_exist_r20m0e_r1/bad', pins={})

    def test_missing_inside_project_still_filenotfound(self):
        with self.assertRaisesRegex(FileNotFoundError, 'directory absent'):
            read_verified_tree('/mnt/primesauce/missing_r20m0e_r1', pins={})

    def test_missing_downloads_still_forbidden(self):
        with self.assertRaisesRegex(ValueError, 'Downloads'):
            read_verified_tree('/mnt/primesauce/Downloads/expired_source_zip', pins={})

    def test_parent_traversal_cannot_escape_project(self):
        with self.assertRaisesRegex(ValueError, 'under /mnt/primesauce'):
            read_verified_tree('/mnt/primesauce/project/../../outside_r20m0e', pins={})

    def test_missing_path_outside_mock_project(self):
        with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
            project = Path(tmp) / 'primesauce'
            with patch.object(tree, 'PROJECT_ROOT', project):
                with self.assertRaises(ValueError):
                    read_verified_tree(str(Path(tmp) / 'outside_missing'), pins={})

    def test_refuse_wrong_hash_even_for_valid_tree(self):
        # This test may not create persistent project authority. Instead unit-
        # test SHA-check behavior by a prospective copy under /dev/shm denied
        # by the hard authority boundary. Confirm the guard, never bypass it.
        with tempfile.TemporaryDirectory(dir='/dev/shm') as root:
            Path(root,'member.py').write_bytes(b'x=1\n')
            with self.assertRaises(ValueError):
                read_verified_tree(root,pins={'member.py':hashlib.sha256(b'x=2\n').hexdigest()})

    def test_valid_digest_not_enough_outside_root(self):
        with tempfile.TemporaryDirectory(dir='/dev/shm') as root:
            Path(root,'member.py').write_bytes(b'x=1\n')
            with self.assertRaises(ValueError):
                read_verified_tree(root,pins={'member.py':hashlib.sha256(b'x=1\n').hexdigest()})

    def test_positive_verified_tree_with_mock_project_boundary(self):
        with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
            project=Path(d)/'primesauce'
            root=project/'persistent'/'r20l'
            (root/'frozen_src').mkdir(parents=True)
            content=b'VALID_INDEPENDENT_SOURCE_TEST = 1\n'
            (root/'frozen_src'/'r20c_core.py').write_bytes(content)
            pins={'frozen_src/r20c_core.py':hashlib.sha256(content).hexdigest()}
            with patch.object(tree,'PROJECT_ROOT',project):
                result=read_verified_tree(str(root),pins=pins)
            self.assertEqual(result,{'frozen_src/r20c_core.py':content})

    def test_verified_tree_rejects_modified_member_under_mock_project_boundary(self):
        with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
            project=Path(d)/'primesauce'
            root=project/'persistent'/'r20l'
            (root/'frozen_src').mkdir(parents=True)
            content=b'UNMODIFIED_AUTHORITY = 1\n'
            path=root/'frozen_src'/'r20c_core.py'
            path.write_bytes(content)
            pins={'frozen_src/r20c_core.py':hashlib.sha256(content).hexdigest()}
            path.write_bytes(b'UNMODIFIED_AUTHORITY = 0\n')
            with patch.object(tree,'PROJECT_ROOT',project):
                with self.assertRaises(ValueError):read_verified_tree(str(root),pins=pins)

    def test_verified_tree_rejects_member_symlink_under_mock_project_boundary(self):
        with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
            project=Path(d)/'primesauce'
            root=project/'persistent'/'r20l'
            (root/'frozen_src').mkdir(parents=True)
            target=project/'x.py';target.write_text('x=1')
            (root/'frozen_src'/'r20c_core.py').symlink_to(target)
            pins={'frozen_src/r20c_core.py':hashlib.sha256(b'x=1').hexdigest()}
            with patch.object(tree,'PROJECT_ROOT',project):
                with self.assertRaises(ValueError):read_verified_tree(str(root),pins=pins)

if __name__=='__main__':unittest.main()
