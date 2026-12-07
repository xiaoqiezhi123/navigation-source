"""Hardware-free invariants for gyro feedback and stopped-only bootstrap."""
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from nav_guard_runtime import Feedback,heading,wrap

CAL=dict(position=[0.,0.,0.],rotation_xyzw=[0.,0.,0.,1.])


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now=1_000_000_000
        root=Path(self.tmp.name)
        self.fb=Feedback(root/'process',root/'cache','sensor-a',clock=lambda:self.now)
        self.fb.set_tracker(3,CAL)
        self.fb.anchor(dict(position=[1,2,3],rotation_xyzw=[0,0,0,1]),1)
        self.ts=1_000_000_000

    def sample(self,gyro=(0,0,0),acc=(0,-9.81,0),duplicate=False):
        self.now+=5_000_000
        if not duplicate:self.ts+=5_000_000
        self.fb.acquired(self.ts,self.ts,acc,gyro)

    def test_left_turn_uses_gravity_axis_not_sensor_z(self):
        for _ in range(201):self.sample((0,-.5,0))
        self.assertAlmostEqual(self.fb.data['angle_deg'],math.degrees(.5),places=3)

    def test_duplicate_gyro_timestamp_is_not_integrated_twice(self):
        for _ in range(100):self.sample((0,-.5,0))
        old=self.fb.data['angle_deg']
        self.sample((0,-.5,0),duplicate=True)
        self.assertEqual(old,self.fb.data['angle_deg'])

    def test_angle_wraparound_is_shortest_signed_rotation(self):
        self.assertAlmostEqual(math.degrees(wrap(math.radians(-358))),2)

    def test_fast_feedback_is_written_without_log_flush(self):
        for _ in range(4):self.sample()
        p=Path(self.tmp.name)/'process/feedback.json'
        row=json.loads(p.read_text())
        self.assertEqual(row['tracker_id'],3)
        self.assertLessEqual(self.now-row['imu_monotonic_ns'],20_000_000)

    def test_static_bootstrap_has_zero_velocity_assumption_and_bias_prior(self):
        self.fb.request_bootstrap('token')
        for _ in range(420):self.sample((.003,0,0))
        req=self.fb.take_request(3)
        self.assertIsNotNone(req)
        self.assertEqual(req['source'],2)
        self.assertEqual(req['acc_bias'],[0,0,0])
        self.assertAlmostEqual(req['gyro_bias'][0],.003)
        self.assertAlmostEqual(req['gravity_body'][1],9.81)
        self.assertIsNone(self.fb.take_request(99))

    def test_unstable_static_window_without_history_fails_explicitly(self):
        self.fb.request_bootstrap('token')
        for i in range(1050):self.sample((0,.3 if i%2 else -.3,0))
        self.assertEqual(self.fb.data['bootstrap_status'],'failed')
        self.assertIsNone(self.fb.take_request(3))

    def test_history_restores_parameters_without_old_position(self):
        self.fb.cache=dict(gyro_bias=[.001,0,0],acc_bias=[0,0,.01],gravity_map=[0,9.81,0])
        self.fb.request_bootstrap('token','cache')
        self.now+=100_000_000;self.sample()
        req=self.fb.take_request(3)
        self.assertEqual(req['source'],3)
        self.assertNotIn('position',req)
        self.assertNotIn('velocity',req)
        self.assertAlmostEqual(req['gravity_body'][1],9.81)

    def test_tracker_change_cancels_pending_restore(self):
        self.fb.request_bootstrap('token')
        for _ in range(420):self.sample()
        self.fb.set_tracker(5,CAL)
        self.assertIsNone(self.fb.take_request(5))
        self.assertIsNone(self.fb.take_request(3))

    def test_bad_cache_parameters_are_rejected(self):
        self.assertFalse(self.fb.valid_parameters(dict(gyro_bias=[99,0,0],acc_bias=[0,0,0],gravity_map=[0,9.81,0])))
        self.assertFalse(self.fb.valid_parameters(dict(gyro_bias=[0,0,0],acc_bias=[0,0,0],gravity_map=[0,0,0])))

    def test_cancel_during_sampling_never_submits_a_bootstrap(self):
        authorized=[True]
        self.fb.authorize_bootstrap=lambda token:authorized[0] and token=='token'
        self.fb.request_bootstrap('token')
        for _ in range(200):self.sample()
        authorized[0]=False
        for _ in range(220):self.sample()
        self.assertIsNone(self.fb.take_request(3))
        self.assertEqual(self.fb.data['bootstrap_status'],'failed')
        self.assertIsNone(self.fb.pending)

    def test_revoked_request_cannot_be_applied_after_sampling(self):
        authorized=[True]
        self.fb.authorize_bootstrap=lambda token:authorized[0]
        self.fb.request_bootstrap('token')
        for _ in range(420):self.sample()
        self.assertIsNotNone(self.fb.request)
        authorized[0]=False
        self.assertIsNone(self.fb.take_request(3))

    def test_cache_gravity_is_rotated_into_current_not_initial_imu_axes(self):
        self.fb.cache=dict(gyro_bias=[0,0,0],acc_bias=[0,0,0],gravity_map=[0,9.81,0])
        # A later roll must transform cached map gravity to the stopped IMU's axes.
        self.fb.q=[math.sin(math.pi/4),0,0,math.cos(math.pi/4)]
        self.fb.request_bootstrap('token','cache')
        self.now+=100_000_000
        self.fb.check_bootstrap(self.now)
        req=self.fb.take_request(3)
        self.assertAlmostEqual(req['gravity_body'][1],0.,places=6)
        self.assertAlmostEqual(req['gravity_body'][2],-9.81,places=6)

    def test_unknown_current_orientation_cannot_claim_valid_history_gravity(self):
        self.fb.cache=dict(gyro_bias=[0,0,0],acc_bias=[0,0,0],gravity_map=[0,9.81,0])
        self.fb.data['angle_error']='时间戳中断'
        self.fb.request_bootstrap('token','cache')
        self.now+=100_000_000;self.fb.check_bootstrap(self.now)
        self.assertIsNone(self.fb.take_request(3))
        self.assertEqual(self.fb.data['bootstrap_status'],'failed')

    def native_frame(self,**fields):
        self.ts+=33_333_333;self.now+=33_333_333
        row=dict(tracker_id=3,timestamp_ns=self.ts,previous_timestamp_ns=self.ts-33_333_333,
            state_before=2,state_after=0,guard_imu_ready=1,guard_mode=1,guard_source=2,
            success=1,pnp=1,integrated=0,sample_count=7,output_gyro_bias=[0,0,0])
        row.update(fields);return row

    def test_bootstrap_applied_is_not_success_until_continuous_inertial_solves(self):
        self.fb.request_bootstrap('token')
        for _ in range(420):self.sample()
        request=self.fb.take_request(3)
        f=self.native_frame(guard_bootstrap_token=request['request_id'])
        self.fb.frame(f)
        self.assertEqual(self.fb.data['bootstrap_status'],'verifying')
        self.assertFalse(self.fb.data['imu_stable'])
        for _ in range(18):self.fb.frame(self.native_frame(guard_bootstrap_token=request['request_id']))
        self.assertTrue(self.fb.data['imu_stable'])
        self.assertEqual(self.fb.data['bootstrap_status'],'success')
        self.assertFalse(self.fb.data['native_initialized'])

    def test_repeated_sample_deficit_never_counts_as_stable(self):
        for _ in range(40):self.fb.frame(self.native_frame(sample_count=3))
        self.assertFalse(self.fb.data['imu_stable'])

    def test_sensor_timestamp_gap_cannot_clear_itself_without_pose_reference(self):
        self.sample();self.ts+=180_000_000;self.sample()
        for _ in range(20):self.sample()
        self.assertIn('angle_error',self.fb.data)

    def test_trusted_fused_orientation_recovers_lost_heading_interval(self):
        self.fb.data['angle_error']='时间戳中断'
        self.fb.bias=[0,0,0]
        self.fb.gyro_history.extend([(self.ts+5_000_000,[0,0,0]),(self.ts+10_000_000,[0,0,0])])
        angle=math.radians(30)
        pose=dict(rotation_xyzw=[0,-math.sin(angle/2),0,math.cos(angle/2)],position=[0,0,0])
        self.fb.rebase_angle(pose,self.ts)
        self.assertNotIn('angle_error',self.fb.data)
        self.assertAlmostEqual(self.fb.data['angle_deg'],30,places=5)

    def test_feedback_disk_io_is_off_sensor_thread_and_close_flushes(self):
        from nav_guard_runtime import atomic_json
        started=threading.Event();release=threading.Event();threads=[]
        def slow_write(path,value):
            threads.append(threading.current_thread().name);started.set();release.wait(1)
            atomic_json(path,value)
        with patch('nav_guard_runtime.atomic_json',side_effect=slow_write):
            fb=Feedback(Path(self.tmp.name)/'async',async_publish=True)
            fb.publish(force=True)
            self.assertTrue(started.wait(1))
            # Publisher is deliberately blocked in I/O, but the sensor producer
            # must still update its in-memory feedback and return.
            fb.acquired(1_000_000,1_000_000,[0,-9.81,0],[0,0,0])
            release.set();fb.close()
        self.assertTrue(all(name=='imu-fast-feedback' for name in threads))
        self.assertTrue((Path(self.tmp.name)/'async/feedback.json').exists())


if __name__=='__main__':unittest.main()
