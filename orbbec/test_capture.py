"""No-camera tests: input fidelity, failure reporting, native snapshots, ownership and bag decoding."""
import ctypes
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

from capture_dataset import DatasetWriter, atomic_json, inspect_inputs
from capture_runtime import CaptureManager, LoggedOdometry, LoggedTracker
from capture_check import inspect_sba, inspect_bags, check
from b0_session import cleanup

HERE = Path(__file__).resolve().parent


class FakeNative:
    def __init__(self):
        self.contexts = []
        self.flushed = 0
    def context(self, *args):
        self.contexts.append(args)
    def flush(self):
        self.flushed += 1
        return 0


class FakeSDK:
    OBFrameType = types.SimpleNamespace(**{n: n for n in ('LEFT_IR_FRAME', 'RIGHT_IR_FRAME', 'ACCEL_FRAME', 'GYRO_FRAME')})
    OBSensorType = types.SimpleNamespace(**{n: n for n in ('LEFT_IR_SENSOR', 'RIGHT_IR_SENSOR', 'ACCEL_SENSOR', 'GYRO_SENSOR')})
    OBFrameAggregateOutputMode = types.SimpleNamespace(ANY_SITUATION=2)
    PlaybackStatus = types.SimpleNamespace(Stopped=0)
    recordings = []
    devices = []
    class Context:
        def query_devices(self):
            return self
        def get_device_by_serial_number(self, serial):
            return FakeSDK.Device(serial)
    class Device:
        def __init__(self, serial):
            self.serial = serial
        def get_device_info(self):
            return self
        def get_serial_number(self):
            return self.serial
    class RecordDevice:
        def __init__(self, device, path, compression):
            self.path = Path(path)
            self.path.write_bytes(b'fixture bag')
            FakeSDK.recordings.append((device, path, compression))
        def pause(self):
            pass
    class Config:
        def enable_stream(self, profile):
            pass
        def set_frame_aggregate_output_mode(self, mode):
            pass
    class Profiles:
        def get_count(self):
            return 1
        def get_stream_profile_by_index(self, index):
            return object()
    class PlaybackDevice:
        def __init__(self, path):
            self.callback = None
        def set_playback_rate(self, speed):
            pass
        def set_playback_status_change_callback(self, callback):
            self.callback = callback
    class Frame:
        def __init__(self, timestamp):
            self.timestamp = timestamp
        def get_timestamp_us(self):
            return self.timestamp
        def get_index(self):
            return 1
        def as_video_frame(self):
            return self
        as_accel_frame = as_video_frame
        as_gyro_frame = as_video_frame
        as_video_stream_profile = as_video_frame
        as_accel_stream_profile = as_video_frame
        as_gyro_stream_profile = as_video_frame
        get_stream_profile = as_video_frame
        def get_width(self):
            return 640
        def get_height(self):
            return 400
        def get_format(self):
            return 'Y8'
        def get_fps(self):
            return 30
        def get_sample_rate(self):
            return '200HZ'
        def get_full_scale_range(self):
            return 'fixture range'
        def get_x(self):
            return 1.
        get_y = get_x
        get_z = get_x
    class Frames:
        def __init__(self, timestamp):
            self.timestamp = timestamp
        def get_frame(self, name):
            return FakeSDK.Frame(self.timestamp)
    class Pipeline:
        def __init__(self, device):
            self.device = device
            self.stops = 0
            FakeSDK.devices.append(device)
        def start(self, config, callback=None):
            if callback:
                callback(FakeSDK.Frames(1000))
                callback(FakeSDK.Frames(2000))
                self.device.callback(FakeSDK.PlaybackStatus.Stopped)
        def stop(self):
            self.stops += 1
        def get_stream_profile_list(self, sensor):
            return FakeSDK.Profiles()
        def wait_for_frames(self, timeout):
            return FakeSDK.Frames(1000)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='capture_test_')
        self.directory = Path(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()

    def test_input_copy_chunk_rotation_and_crc(self):
        writer = DatasetWriter(self.directory, chunk_bytes=20)
        image = np.arange(12, dtype=np.uint8).reshape(3, 4)
        writer.emit('api_imu', tracker_id=1, timestamp_ns=1)
        writer.emit('api_track_begin', tracker_id=1, timestamp_ns=2, call_id='1:1', images=[image, image])
        image[:] = 99
        writer.emit('api_track_end', call_id='1:1')
        result = writer.close()
        self.assertEqual(result['written'], 3)
        self.assertFalse(inspect_inputs(self.directory)['errors'])
        self.assertEqual((self.directory/'tracker_inputs/images_00000.bin').read_bytes(), bytes(range(12)))
        self.assertEqual(len(list((self.directory/'tracker_inputs').glob('*.bin'))), 2)
        with (self.directory/'tracker_inputs/images_00000.bin').open('r+b') as f:
            f.write(b'x')
        self.assertIn('图像校验失败', inspect_inputs(self.directory)['errors'])

    def test_buffer_overflow_fails_without_silent_drop(self):
        writer = DatasetWriter(self.directory, max_bytes=4)
        with self.assertRaises(RuntimeError):
            writer.emit('api_track_begin', images=[np.zeros((8, 8), np.uint8)])
        status = writer.close()
        self.assertEqual(status['dropped'], 1)
        self.assertTrue(status['error'])
        self.assertEqual(writer.close(), status)

    def test_write_failure_is_reported(self):
        (self.directory/'events.jsonl').mkdir()
        writer = DatasetWriter(self.directory)
        writer.worker.join(timeout=2)
        self.assertIsNotNone(writer.error)
        with self.assertRaises(RuntimeError):
            writer.emit('test')
        self.assertTrue(writer.close()['error'])

    def test_imu_order_and_unfinished_call_detection(self):
        writer = DatasetWriter(self.directory)
        writer.emit('api_track_begin', tracker_id=1, timestamp_ns=20, call_id='1:1', images=[np.zeros((1,1),np.uint8)])
        writer.emit('api_imu', tracker_id=1, timestamp_ns=19)
        writer.close()
        errors = inspect_inputs(self.directory)['errors']
        self.assertTrue(any('倒退' in e for e in errors))
        self.assertTrue(any('结束' in e for e in errors))

    def test_odometry_adapter_preserves_arguments_and_native_context(self):
        writer = DatasetWriter(self.directory)
        native = FakeNative()
        calls = []
        pose = types.SimpleNamespace(rotation=[0,0,0,1], translation=[1,2,3])
        original = types.SimpleNamespace(
            register_imu_measurement=lambda *a: calls.append(('imu',a)),
            track=lambda *a,**kw: (calls.append(('track',a,kw)) or
                types.SimpleNamespace(world_from_rig=types.SimpleNamespace(pose=pose))))
        manager = types.SimpleNamespace(writer=writer, native=native, check=writer.check)
        logged = LoggedOdometry(original, manager, 4)
        measurement = types.SimpleNamespace(timestamp_ns=10, linear_accelerations=[1,2,3], angular_velocities=[4,5,6])
        logged.register_imu_measurement(0, measurement)
        images = [np.zeros((2,3),np.uint8), np.ones((2,3),np.uint8)]
        internals = types.SimpleNamespace(num_desired_tracks=300)
        logged.track(20, images, None, None, internals)
        writer.close()
        self.assertIs(calls[1][1][1], images)
        self.assertIs(calls[1][1][4], internals)
        self.assertEqual(native.contexts, [(4,20),(-1,-1)])
        self.assertFalse(inspect_inputs(self.directory)['errors'])

    def test_two_pipelines_share_device_and_recording_survives_switch(self):
        FakeSDK.recordings.clear()
        FakeSDK.devices.clear()
        native = FakeNative()
        manager = CaptureManager(self.directory, FakeSDK, native)
        ir = manager.open_pipeline('serial')
        imu = manager.open_pipeline('serial')
        ir.start(None)
        imu.start(None)
        ir.stop()
        ir.start(None)
        manager.close()
        manager.close()
        self.assertIs(FakeSDK.devices[0], FakeSDK.devices[1])
        self.assertEqual(len(FakeSDK.recordings), 3)
        self.assertTrue(all(not r[2] for r in FakeSDK.recordings))
        self.assertEqual(native.flushed, 1)
        self.assertEqual(ir.original.stops, 2)
        self.assertEqual(imu.original.stops, 1)

    def test_start_failure_closes_recorder_and_writer(self):
        manager = CaptureManager(self.directory, FakeSDK, FakeNative())
        ir = manager.open_pipeline('serial')
        ir.original.start = mock.Mock(side_effect=RuntimeError('start failed'))
        with self.assertRaises(RuntimeError):
            ir.start(None)
        manager.close()
        self.assertIsNone(manager.recorder)
        self.assertFalse(manager.writer.worker.is_alive())

    def test_live_stream_metadata_keeps_raw_imu_and_both_ir_timestamps(self):
        manager = CaptureManager(self.directory, FakeSDK, FakeNative())
        ir = manager.open_pipeline('serial')
        imu = manager.open_pipeline('serial')
        ir.start(None)
        imu.start(None)
        self.assertIsNotNone(ir.wait_for_frames(100))
        self.assertIsNotNone(imu.wait_for_frames(100))
        manager.close()
        values = [json.loads(x) for x in (self.directory/'events.jsonl').read_text().splitlines()]
        values = [x for x in values if x['kind']=='sensor_observed']
        self.assertEqual(len(values[0]['samples']),2)
        self.assertEqual(values[0]['samples'][0]['fps'],30)
        self.assertEqual(values[1]['samples'][0]['sample_rate'],'200HZ')
        self.assertEqual(values[1]['samples'][1]['xyz'],[1.,1.,1.])

    def test_localize_images_are_binary_and_callback_is_preserved(self):
        writer = DatasetWriter(self.directory)
        called = []
        def localize(folder, timestamp, guess, images, settings, started, finished):
            finished(None, 'fixture')
        original = types.SimpleNamespace(odom=object(), localize_in_map=localize)
        manager = types.SimpleNamespace(writer=writer, closed=False)
        tracker = LoggedTracker(original, manager, 1)
        tracker.localize_in_map('map', 10, None, [np.ones((2,2),np.uint8)], object(), None,
                                lambda *args: called.append(args))
        writer.close()
        events = [json.loads(x) for x in (self.directory/'events.jsonl').read_text().splitlines()]
        self.assertIn('images', events[0])
        self.assertEqual(called, [(None,'fixture')])

    def test_checker_decodes_all_sensor_types_without_context(self):
        (self.directory/'raw').mkdir()
        (self.directory/'raw/one.bag').write_bytes(b'fixture')
        with mock.patch.object(FakeSDK, 'Context', side_effect=AssertionError('opened live device')):
            result = inspect_bags(self.directory, FakeSDK)
        self.assertFalse(result[0]['errors'])
        self.assertEqual(set(result[0]['counts']), set(FakeSDK.OBFrameType.__dict__))
        self.assertTrue(all(v == 2 for v in result[0]['counts'].values()))

    def test_missing_initialization_is_not_marked_complete(self):
        writer = DatasetWriter(self.directory)
        writer.close()
        atomic_json(self.directory/'runtime_status.json', dict(cleanup_errors=[],native_flush_rc=0))
        with mock.patch('builtins.print'):
            result = check(self.directory)
        self.assertFalse(result['complete'])
        self.assertFalse(result['initialization_observed'])

    def test_cleanup_never_signals_unrelated_keyboard_process(self):
        token = 'capture-test-'+str(os.getpid())
        command = [sys.executable, '-c', 'import time; time.sleep(60)']
        foreign = subprocess.Popen(command)
        child = subprocess.Popen(command, env=dict(os.environ, B0_RUN_TOKEN=token))
        try:
            self.assertFalse(cleanup(token, grace=.2))
            child.wait(timeout=2)
            self.assertIsNone(foreign.poll())
        finally:
            for process in (foreign,child):
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=2)

    def test_native_snapshot_deep_copy_and_raw_preintegration(self):
        libraries = list((HERE/'.capture_native').glob('*/build.json'))
        self.assertTrue(libraries, '先运行 build_capture_native.py')
        path = max(libraries,key=lambda p:p.stat().st_mtime_ns).parent/'libcuvslam.so'
        program = '''import ctypes,sys
a=ctypes.CDLL(sys.argv[1])
a.cuvslam_capture_context.argtypes=[ctypes.c_int64,ctypes.c_int64]
a.cuvslam_capture_context(7,123456)
assert a.cuvslam_capture_fixture()==0
'''
        subprocess.run([sys.executable,'-c',program,str(path)],check=True,
                       env=dict(os.environ, CUVSLAM_CAPTURE_DIR=str(self.directory)))
        value = json.loads((self.directory/'sba/init_1.json').read_text())
        self.assertEqual(value['input']['points'][0][0][0],1)
        self.assertEqual(value['output']['points'][0][0][0],4)
        self.assertEqual(value['tracker_id'],7)
        self.assertEqual(len(value['input']['rig_poses'][0]['preintegration']['measurements']),2)
        self.assertFalse(inspect_sba(self.directory)['errors'])

    def _session_fixture(self, behavior, input_text=None, interrupt=False):
        # Exercise the real session manager in a subprocess with a fake camera worker.
        fixture = self.directory/'orbbec'
        fixture.mkdir(exist_ok=True)
        names = ('run_vio_tasknav_finally_diag.py', 'run_vio_finally.py', 'camera_utils.py', 'anchor_layer.py',
                 'capture_runtime.py', 'capture_dataset.py', 'capture_native_snapshot.hpp', 'b0_native.py')
        for name in names:
            (fixture/name).write_text('fixture\n')
        worker = '''import signal,time,sys
def stop(sig,frame):
    print('FIXTURE_CLEAN',flush=True)
    raise SystemExit(0)
signal.signal(signal.SIGINT,stop)
print('FIXTURE_READY',flush=True)
'''
        if behavior == 'quit':
            worker += "assert input().strip()=='quit'\nprint('FIXTURE_CLEAN',flush=True)\n"
        elif behavior == 'fail':
            worker += "raise RuntimeError('fixture camera startup failure')\n"
        else:
            worker += 'while True: time.sleep(.1)\n'
        (fixture/'run_vio_capture.py').write_text(worker)
        build = self.directory/'build'
        build.mkdir(exist_ok=True)
        (build/'build.json').write_text('{"baseline_build_id":"fixture"}')
        # Popen is still real; only device/native preparation and the independent checker are replaced.
        program = '''import os,sys
from pathlib import Path
from unittest import mock
sys.path.insert(0,sys.argv[1])
import capture_session as c
real_popen=c.subprocess.Popen
def popen(command,**kw):
    kw['env'].pop('LD_PRELOAD',None)
    return real_popen(command,**kw)
c.HERE=Path(sys.argv[2]); c.DESK=Path(sys.argv[3])
c.DESK.mkdir(exist_ok=True)
with mock.patch.object(c,'prepare',return_value=Path(sys.argv[4])), \\
     mock.patch.object(c,'build_id',return_value='fixture'), \\
     mock.patch.object(c,'build_probe',return_value=Path('/tmp/not_loaded.so')), \\
     mock.patch.object(c,'existing',return_value=[]), \\
     mock.patch.object(c.subprocess,'Popen',side_effect=popen), \\
     mock.patch.object(c.subprocess,'call',return_value=0):
    raise SystemExit(c.main(['--skip-startup-localize','--output-root',sys.argv[3]]))
'''
        args = [sys.executable,'-u','-c',program,str(HERE),str(fixture),str(self.directory/'runs'),str(build)]
        if interrupt:
            p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            prefix = []
            try:
                deadline = time.monotonic()+10
                while time.monotonic() < deadline:
                    line = p.stdout.readline()
                    prefix.append(line)
                    if 'FIXTURE_READY' in line:
                        break
                p.send_signal(__import__('signal').SIGINT)
                tail, _ = p.communicate(timeout=10)
                return p.returncode, ''.join(prefix)+tail
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
        result = subprocess.run(args,input=input_text,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=15)
        return result.returncode,result.stdout

    def test_session_quit_and_immediate_second_run(self):
        for _ in range(2):
            rc, output = self._session_fixture('quit', input_text='quit\n')
            self.assertEqual(rc,0,output)
            self.assertIn('FIXTURE_CLEAN',output)
            self.assertIn('本轮清理完成',output)
        self.assertEqual(len(list((self.directory/'runs').glob('cuvslam_capture_*'))),2)

    def test_session_start_failure_still_cleans_up(self):
        rc, output = self._session_fixture('fail')
        self.assertNotEqual(rc,0)
        self.assertIn('本轮清理完成',output)
        self.assertNotIn('cleanup_survivors": [\n',output)

    def test_session_ctrl_c_runs_worker_cleanup(self):
        rc, output = self._session_fixture('wait', interrupt=True)
        self.assertEqual(rc,0,output)
        self.assertIn('FIXTURE_CLEAN',output)
        self.assertIn('本轮清理完成',output)

    def test_complete_three_part_dataset_then_detect_bad_snapshot_association(self):
        self.test_native_snapshot_deep_copy_and_raw_preintegration()
        writer = DatasetWriter(self.directory)
        writer.emit('api_imu', tracker_id=7, timestamp_ns=1000)
        writer.emit('api_track_begin', tracker_id=7, timestamp_ns=123456, call_id='7:1',
                    images=[np.zeros((400,640),np.uint8)])
        writer.emit('api_track_end', call_id='7:1')
        writer.close()
        atomic_json(self.directory/'run.json', dict(exit_code=0,cleanup_survivors=[]))
        atomic_json(self.directory/'runtime_status.json',dict(cleanup_errors=[],native_flush_rc=0))
        (self.directory/'raw').mkdir()
        (self.directory/'raw/segment_0000.bag').write_bytes(b'fixture')
        with mock.patch('builtins.print'):
            result = check(self.directory,FakeSDK)
        self.assertTrue(result['complete'],result['errors'])
        path = self.directory/'sba/init_1.json'
        value = json.loads(path.read_text())
        value['tracker_id'] = 999
        atomic_json(path,value)
        with mock.patch('builtins.print'):
            result = check(self.directory,FakeSDK)
        self.assertFalse(result['complete'])
        self.assertTrue(any('对应' in e for e in result['errors']))


if __name__ == '__main__':
    unittest.main()
