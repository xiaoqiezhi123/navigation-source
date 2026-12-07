"""Physical invariants and recorder/report lifecycle, without cameras or robot IO."""
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from imu_height_diag import Session, LoggedTracker
from imu_height_report import derive, projected_samples, process, report, rotation


def frame(**overrides):
    row = dict(kind='frame', role='travel', tracker_id=1, timestamp_ns=1_000_000_000,
        previous_timestamp_ns=900_000_000, state_before=2, state_after=2,
        pnp=1, integrated=0, success=1, observations=100, gravity_valid_before=1,
        gravity_valid_after=1, init_attempts=0, init_success=0,
        sample_count=1, samples_saved=1, samples_omitted=0,
        dt_s=.1, event_ms=0., previous_position=[0., 0., 0.], previous_rotation=np.eye(3).ravel().tolist(),
        previous_velocity=[0., 0., 0.], previous_acc_bias=[0., 0., 0.], previous_gyro_bias=[0., 0., 0.],
        original_acc_bias=[0., 0., 0.], original_gyro_bias=[0., 0., 0.],
        delta_velocity=[0., -.981, 0.], delta_position=[0., -.04905, 0.],
        gravity_before=[0., 9.81, 0.], gravity_after=[0., 9.81, 0.],
        output_position=[0., 0., 0.], output_rotation=np.eye(3).ravel().tolist(),
        output_velocity=[0., 0., 0.], output_acc_bias=[0., 0., 0.], output_gyro_bias=[0., 0., 0.],
        track_wall_ms=5., track_cpu_ms=3., diagnostic_capture_ms=.1,
        samples=[[1_000_000_000, 0., -9.81, 0., 0., 0., 0., .1]])
    row.update(overrides)
    return row


class ProjectionTests(unittest.TestCase):
    def test_stationary_gravity_cancels_and_does_not_change_height(self):
        row = derive(frame(), (np.eye(3), np.zeros(3)))
        self.assertAlmostEqual(row['f_h_mean_m_s2'], 9.81)
        self.assertAlmostEqual(row['g_h_m_s2'], -9.81)
        self.assertAlmostEqual(row['a_h_mean_m_s2'], 0)
        self.assertAlmostEqual(row['imu_predicted_dh_m'], 0)

    def test_residual_acceleration_produces_expected_displacement(self):
        row = derive(frame(delta_velocity=[0, -.991, 0], delta_position=[0, -.04955, 0]),
                     (np.eye(3), np.zeros(3)))
        self.assertAlmostEqual(row['a_h_mean_m_s2'], .1)
        self.assertAlmostEqual(row['imu_predicted_dh_m'], .0005)

    def test_nonzero_vertical_velocity_changes_height_even_zero_acceleration(self):
        row = derive(frame(previous_velocity=[0, -.2, 0]), (np.eye(3), np.zeros(3)))
        self.assertAlmostEqual(row['a_h_mean_m_s2'], 0)
        self.assertAlmostEqual(row['imu_predicted_dh_m'], .02)

    def test_map_rotation_is_applied_and_normal_is_not_a_sensor_axis(self):
        r = rotation([0, 0, np.sin(np.pi/4), np.cos(np.pi/4)])
        f = frame(gravity_before=(r.T@np.array([0., 9.81, 0.])).tolist(),
                  delta_velocity=(r.T@np.array([0., -.981, 0.])).tolist(),
                  delta_position=(r.T@np.array([0., -.04905, 0.])).tolist())
        result = derive(f, (r, np.zeros(3)))
        self.assertAlmostEqual(result['a_h_mean_m_s2'], 0)
        self.assertAlmostEqual(result['imu_predicted_dh_m'], 0)

    def test_uninitialized_gravity_is_missing_not_a_fake_zero(self):
        row = derive(frame(gravity_valid_before=0), (np.eye(3), np.zeros(3)))
        self.assertFalse(row['gravity_compensation_valid'])
        self.assertNotIn('a_h_mean_m_s2', row)
        self.assertEqual(projected_samples(frame(gravity_valid_before=0), (np.eye(3), np.zeros(3))), [])

    def test_original_bias_is_used_in_sample_propagation(self):
        f = frame(original_acc_bias=[0, .2, 0], samples=[[1_000_000_000, 0, -9.61, 0, 0, 0, 0, .1]])
        self.assertAlmostEqual(projected_samples(f, (np.eye(3), np.zeros(3)))[0]['a_h_propagated_m_s2'], 0)

    def test_truncated_native_interval_is_not_treated_as_complete(self):
        row = derive(frame(samples_omitted=100), (np.eye(3), np.zeros(3)))
        self.assertFalse(row['gravity_compensation_valid'])
        self.assertNotIn('a_h_mean_m_s2', row)


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)

    def test_writer_drains_on_close_and_second_run_has_independent_logs(self):
        for name in ['first', 'second']:
            s = Session(self.directory/name, None)
            for i in range(100):
                s.emit('measurement', timestamp_ns=i)
            s.close()
            status = json.loads((s.directory/'status.json').read_text())
            self.assertTrue(status['closed'])
            self.assertEqual(status['dropped'], 0)
            rows = [json.loads(line) for line in (s.directory/'events.jsonl').read_text().splitlines()]
            self.assertEqual(sum(row['kind'] == 'measurement' for row in rows), 100)
        with self.assertRaises(FileExistsError):
            Session(self.directory/'first', None)

    def test_backpressure_drops_diagnostics_and_does_not_block_tracking(self):
        gate = threading.Event()
        original = Session._write
        def delayed(instance):
            gate.wait(timeout=2)
            original(instance)
        with patch.object(Session, '_write', delayed):
            s = Session(self.directory/'overflow', None, max_queue=1)
            for i in range(100):
                s.emit('measurement', i=i)
            self.assertGreater(s.dropped, 0)
            gate.set()
            s.close()
        self.assertTrue(json.loads((s.directory/'status.json').read_text())['closed'])

    def test_wrapper_returns_identical_result_and_passes_input_objects(self):
        token = object()
        history = []
        native = SimpleNamespace(context=lambda x: history.append(('context', x)), read=lambda:frame(timestamp_ns=123))
        s = Session(self.directory/'pass', native)
        class Tracker:
            def track(self, *args, **kw):
                history.append(('track', args, kw))
                return token
            def register_imu_measurement(self, *args):
                history.append(('register', args))
        t = LoggedTracker(Tracker(), s, 1, 'travel')
        images, internals = object(), object()
        self.assertIs(t.track(123, images, internals=internals), token)
        entry = next(item for item in history if item[0] == 'track')
        self.assertEqual(entry[1][0], 123)
        self.assertIs(entry[1][1], images)
        self.assertIs(entry[2]['internals'], internals)
        self.assertEqual(history[-1], ('context', -1))
        m = SimpleNamespace(timestamp_ns=12, linear_accelerations=(1, 2, 3), angular_velocities=(4, 5, 6))
        t.register_imu_measurement(0, m)
        self.assertIs(history[-1][1][1], m)
        s.close()

    def test_tracker_error_is_propagated_and_native_context_is_released(self):
        contexts = []
        s = Session(self.directory/'exception', SimpleNamespace(context=contexts.append))
        class Tracker:
            def track(self, *args, **kw):
                raise ValueError('original tracker failure')
        with self.assertRaisesRegex(ValueError, 'original tracker failure'):
            LoggedTracker(Tracker(), s, 2, 'travel').track(123, [])
        self.assertEqual(contexts, [2, -1])
        s.close()

    def make_recording(self):
        d = self.directory/'recording'
        d.mkdir()
        calibration = dict(position=[0, 0, 0], rotation_xyzw=[0, 0, 0, 1])
        rows = [dict(kind='tracker_create', tracker_id=1, role='travel', imu_calibration=[dict(rig_from_imu=calibration)]),
                frame(init_attempts=1, init_success=1),
                dict(kind='publish', tracker_id=1, anchored=True, timestamp_ns=1_000_000_000,
                     wall_time_ns=1_000_000_000, monotonic_ns=1_000_000_000,
                     position=[0, -.3, 0], rotation_xyzw=[0, 0, 0, 1])]
        (d/'events.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows)+'{"partial":')
        return d

    def test_report_keeps_partial_run_and_marks_missing_shutdown_status(self):
        d = self.make_recording()
        result = process(d, plot=False)
        self.assertFalse(result['status']['closed'])
        self.assertEqual(result['malformed_lines'], 1)
        self.assertAlmostEqual(result['trackers'][0]['height_first_m'], .3)
        self.assertAlmostEqual(result['max_abs_a_h_mean_m_s2'], 0)

    def test_report_renders_chinese_axes_and_csv_without_gpu(self):
        d = self.make_recording()
        data = report(d)
        self.assertGreaterEqual(len(data['processes'][0]['plots']), 1)
        self.assertTrue((d/'tracker_0001_高度曲线.png').is_file())
        self.assertTrue((d/'报告.html').is_file())
        self.assertTrue((d/'融合逐帧.csv').is_file())


if __name__ == '__main__':
    unittest.main()
