"""SDK-free IMU watermark and chronological-registration regression checks."""
import ast
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace
import unittest
from vio_handoff import TrackerImuBuffer


class AlignmentTests(unittest.TestCase):
    def sample(self,ms):
        return SimpleNamespace(timestamp_ns=int(ms*1e6),linear_accelerations=[0,-9.81,0],angular_velocities=[0,0,0])

    def test_late_samples_are_waited_for_then_all_registered_before_track(self):
        buffer=TrackerImuBuffer();q=queue.Queue();stop=threading.Event()
        for ms in [70,75]:q.put(self.sample(ms))
        def arrive():
            time.sleep(.005)
            for ms in [80,85,90,95,100,105]:q.put(self.sample(ms))
        producer=threading.Thread(target=arrive);producer.start()
        self.assertTrue(buffer.prepare(100_000_000,q,stop,timeout_s=.05,
            max_lag_ns=6_000_000,require_watermark=True))
        producer.join(1)
        # Execute the real registration helper without importing camera SDKs.
        source=ast.parse((Path(__file__).parent/'run_vio_finally.py').read_text())
        fn=next(node for node in source.body if isinstance(node,ast.FunctionDef) and node.name=='register_imu_until')
        future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
        module=ast.fix_missing_locations(ast.Module(body=[future,fn],type_ignores=[]))
        scope=dict(queue=queue,vslam=SimpleNamespace(ImuMeasurement=SimpleNamespace))
        exec(compile(module,'registration_helper','exec'),scope)
        seen=[];tracker=SimpleNamespace(register_imu_measurement=lambda index,m:seen.append(m.timestamp_ns))
        buffer.last_timestamp=scope['register_imu_until'](tracker,q,buffer.pending,100_000_000,buffer.last_timestamp)
        buffer.tracked(100_000_000)
        self.assertEqual(seen,[int(ms*1e6) for ms in [70,75,80,85,90,95,100]])
        self.assertEqual(buffer.pending[0].timestamp_ns,105_000_000)

    def test_timeout_does_not_advance_last_tracked_image(self):
        buffer=TrackerImuBuffer();buffer.tracked(66_666_667);q=queue.Queue()
        q.put(self.sample(95))
        self.assertFalse(buffer.prepare(100_000_000,q,threading.Event(),timeout_s=0,
            max_lag_ns=6_000_000,require_watermark=True))
        self.assertEqual(buffer.last_image,66_666_667)
        self.assertEqual(buffer.reason,'imu_not_fresh')

    def test_anchor_request_cancels_imu_wait(self):
        requested=threading.Event();requested.set()
        buffer=TrackerImuBuffer()
        self.assertFalse(buffer.prepare(100_000_000,queue.Queue(),threading.Event(),requested,
            require_watermark=True))
        self.assertEqual(buffer.reason,'cancelled')


if __name__=='__main__':unittest.main()
