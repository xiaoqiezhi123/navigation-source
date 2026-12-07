"""Use temporary files to test rollback; never switch the real workspace during testing."""
import fcntl
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

# parents: orbbec -> examples -> cuVSLAM-main -> cuVSLAM-finally3 -> project root.
MANAGER = Path(__file__).resolve().parent.parents[3]/'版本切换/采集版本管理.py'
spec = importlib.util.spec_from_file_location('capture_version_manager', MANAGER)
version = importlib.util.module_from_spec(spec)
spec.loader.exec_module(version)


class VersionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='capture_version_test_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.package = self.root/'package'
        self.package.mkdir()
        self.manifest = dict(schema=1,shared=[],added=[],installed_native={})
        for name in ('first.py','second.py'):
            target = self.root/name
            target.write_text('after '+name)
            for label in ('before','after'):
                path = self.package/label/name
                path.parent.mkdir(exist_ok=True)
                path.write_text(label+' '+name)
            self.manifest['shared'].append(dict(target=str(target),before='before/'+name,after='after/'+name,
                before_sha256=version.digest(self.package/'before'/name),
                after_sha256=version.digest(self.package/'after'/name)))
        target = self.root/'new.py'
        target.write_text('new capture file')
        (self.package/'after/new.py').write_text('new capture file')
        self.manifest['added'].append(dict(target=str(target),after='after/new.py',after_sha256=version.digest(target)))
        (self.package/'manifest.json').write_text(json.dumps(self.manifest))
        version.atomic_state(self.package,True)
        self.lock = self.root/'session.lock'
        self.native = self.root/'libcuvslam.so'
        self.native.write_bytes(b'unchanged native library')

    def switch(self, action):
        return version.switch(action,self.package,self.lock,lambda: [])

    def test_disable_restores_originals_and_preserves_native_and_dataset(self):
        data = self.root/'capture_data'
        data.mkdir()
        (data/'one.bag').write_bytes(b'data')
        self.switch('disable')
        self.assertEqual((self.root/'first.py').read_text(),'before first.py')
        self.assertTrue((self.root/'new.py').exists())
        self.assertEqual((data/'one.bag').read_bytes(),b'data')
        self.assertEqual(self.native.read_bytes(),b'unchanged native library')
        with self.assertRaisesRegex(RuntimeError,'已回退'):
            version.verify(self.package)

    def test_enable_round_trip_and_restore_missing_added_file(self):
        self.switch('disable')
        (self.root/'new.py').unlink()
        self.switch('enable')
        self.assertEqual((self.root/'first.py').read_text(),'after first.py')
        self.assertEqual((self.root/'new.py').read_text(),'new capture file')
        version.verify(self.package)

    def test_new_user_edits_are_preserved(self):
        (self.root/'second.py').write_text('user change')
        with self.assertRaisesRegex(RuntimeError,'后续修改'):
            self.switch('disable')
        self.assertEqual((self.root/'first.py').read_text(),'after first.py')
        self.assertEqual((self.root/'second.py').read_text(),'user change')

    def test_corrupt_backup_stops_before_changes(self):
        (self.package/'before/second.py').write_text('corrupt')
        with self.assertRaisesRegex(RuntimeError,'校验失败'):
            self.switch('disable')
        self.assertEqual((self.root/'first.py').read_text(),'after first.py')

    def test_running_process_and_busy_lock_both_prevent_switch(self):
        with self.assertRaisesRegex(RuntimeError,'仍在运行'):
            version.switch('disable',self.package,self.lock,lambda:[123])
        with self.lock.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError,'会话仍在运行'):
                self.switch('disable')
        self.assertEqual((self.root/'first.py').read_text(),'after first.py')

    def test_partial_copy_failure_rolls_back_transaction(self):
        real = version.atomic_copy
        count = 0
        def copy(source,target):
            nonlocal count
            count += 1
            if count == 2:
                raise OSError('fixture failure')
            real(source,target)
        with mock.patch.object(version,'atomic_copy',side_effect=copy):
            with self.assertRaises(OSError):
                self.switch('disable')
        self.assertEqual((self.root/'first.py').read_text(),'after first.py')
        self.assertTrue(version.load(self.package)[1]['enabled'])

    def test_start_guard_detects_modified_capture_code(self):
        (self.root/'new.py').write_text('changed')
        with self.assertRaisesRegex(RuntimeError,'不一致'):
            version.verify(self.package)


if __name__ == '__main__':
    unittest.main()
