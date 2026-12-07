"""Small, physical-invariant checks for XYZ displacement and true mode labels."""
import unittest
from pathlib import Path
import tempfile
import json
import numpy as np
from test_imu_height_diag import frame
from xyz_motion_dashboard import displacement, mode, components, select_latest, raw_imu_streams, read

CAL = dict(position=[0, 0, 0], rotation_xyzw=[0, 0, 0, 1])


class MotionTests(unittest.TestCase):
    def test_stationary_gravity_compensation_gives_zero_prediction(self):
        _, imu = displacement(frame(delta_rotation=np.eye(3).ravel().tolist()), CAL, np.eye(3))
        np.testing.assert_allclose(imu, [0, 0, 0], atol=1e-8)

    def test_current_velocity_and_acceleration_are_integrated_in_three_axes(self):
        f = frame(previous_velocity=[1, 2, 3], gravity_before=[0, 0, 0],
                  delta_position=[.01, .02, .03], delta_rotation=np.eye(3).ravel().tolist())
        _, imu = displacement(f, CAL, np.eye(3))
        np.testing.assert_allclose(imu, [.11, .22, .33], atol=1e-8)

    def test_map_rotation_changes_both_estimates_identically(self):
        f = frame(visual_valid=1, visual_position=[1, 0, 0], visual_rotation=np.eye(3).ravel().tolist(),
                  previous_velocity=[10, 0, 0], gravity_before=[0, 0, 0], delta_position=[0, 0, 0],
                  delta_rotation=np.eye(3).ravel().tolist())
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        vis, imu = displacement(f, CAL, r)
        np.testing.assert_allclose(vis, [0, 1, 0])
        np.testing.assert_allclose(imu, [0, 1, 0])

    def test_fused_pose_is_never_mislabeled_as_visual(self):
        f = frame(pnp_position=[1, 2, 3], delta_rotation=np.eye(3).ravel().tolist())
        vis, _ = displacement(f, CAL, np.eye(3))
        self.assertIsNone(vis)
        self.assertEqual(mode(f), 1)

    def test_initialization_frame_is_labeled_by_solver_that_really_ran(self):
        f = frame(state_before=0, state_after=2, pnp=1, pnp_position=[.1, .2, .3])
        vis, imu = displacement(f, CAL, np.eye(3))
        self.assertEqual(mode(f), 0)
        np.testing.assert_allclose(vis, [.1, .2, .3])
        self.assertIsNone(imu)

    def test_pure_imu_uses_actual_fallback_output(self):
        f = frame(pnp=0, integrated=1, fallback_position=[.4, .5, .6])
        _, imu = displacement(f, CAL, np.eye(3))
        self.assertEqual(mode(f), 2)
        np.testing.assert_allclose(imu, [.4, .5, .6])

    def test_failure_is_missing_not_zero(self):
        f = frame(success=0, pnp=0, state_before=0, gravity_valid_before=0)
        vis, imu = displacement(f, CAL, np.eye(3))
        self.assertEqual(mode(f), 3)
        self.assertIsNone(vis)
        self.assertIsNone(imu)

    def test_old_log_has_no_invented_prior_and_uses_successful_pnp_output(self):
        f = frame(previous_position=[10, 0, 0], pnp_position=[10.2, 0, 0],
                  output_position=[999, 999, 999], delta_rotation=np.eye(3).ravel().tolist())
        _, _, prior, final = components(f, CAL, np.eye(3))
        self.assertIsNone(prior)
        np.testing.assert_allclose(final, [.2, 0, 0])

    def test_prior_residual_is_previous_posterior_minus_actual_prior_center(self):
        identity = np.eye(3).ravel().tolist()
        f = frame(previous_position=[10, 0, 0], prior_valid=1,
                  prior_position=[10, 0, 0], prior_rotation=identity,
                  prior_posterior_position=[10.05, 0, 0], prior_posterior_rotation=identity,
                  inertial_pnp_valid=1, inertial_pnp_position=[10.3, 0, 0],
                  inertial_pnp_rotation=identity, delta_rotation=identity)
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        _, _, prior, final = components(f, CAL, r)
        np.testing.assert_allclose(prior, [0, .05, 0], atol=1e-10)
        np.testing.assert_allclose(final, [0, .3, 0], atol=1e-10)

    def test_prior_position_residual_accounts_for_rig_lever_arm(self):
        identity = np.eye(3).ravel().tolist()
        rotated = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).ravel().tolist()
        f = frame(prior_valid=1, prior_position=[0, 0, 0], prior_rotation=identity,
                  prior_posterior_position=[0, 0, 0], prior_posterior_rotation=rotated,
                  pnp_position=[0, 0, 0], delta_rotation=identity)
        cal = dict(position=[1, 0, 0], rotation_xyzw=[0, 0, 0, 1])
        _, _, prior, _ = components(f, cal, np.eye(3))
        np.testing.assert_allclose(prior, [1, -1, 0], atol=1e-10)

    def test_visual_initialization_frame_is_not_fused_inertial_output(self):
        f = frame(state_before=0, state_after=2, pnp_position=[1, 2, 3])
        _, _, prior, final = components(f, CAL, np.eye(3))
        self.assertIsNone(prior)
        self.assertIsNone(final)

    def test_imu_fallback_is_not_reported_as_inertial_pnp_output(self):
        f = frame(pnp=0, integrated=1, fallback_position=[.4, .5, .6])
        _, _, prior, final = components(f, CAL, np.eye(3))
        self.assertIsNone(prior)
        self.assertIsNone(final)

    def test_latest_selection_uses_capture_names_and_excludes_empty_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['run_20260101_010000_a', 'run_20260102_010000_b', 'run_20260103_010000_c']:
                p = root/name/'slam_one'
                p.mkdir(parents=True)
                (p/'events.jsonl').write_text('')
            (root/'run_20260104_010000_empty').mkdir()
            selected = select_latest(root, 2)
            self.assertEqual([p.name for p in selected],
                             ['run_20260103_010000_c', 'run_20260102_010000_b'])
            with self.assertRaises(ValueError):
                select_latest(root, 0)

    def test_invalid_imu_rotation_is_missing_without_hiding_valid_visual_data(self):
        f = frame(visual_valid=1, visual_position=[.1, .2, .3],
                  visual_rotation=np.eye(3).ravel().tolist(), pnp_position=[.2, .3, .4],
                  delta_rotation=[None]*9)
        visual, imu, prior, final = components(f, CAL, np.eye(3))
        np.testing.assert_allclose(visual, [.1, .2, .3])
        self.assertIsNone(imu)
        self.assertIsNone(prior)
        np.testing.assert_allclose(final, [.2, .3, .4])

    def test_raw_six_axes_keep_gravity_values_and_independent_gyro_timestamp(self):
        event = dict(timestamp_ns=1_010_000_000, gyro_timestamp_ns=1_005_000_000,
                     acceleration=[.1, -9.81, .3], gyro=[.01, -.02, .03])
        raw = raw_imu_streams([event], {event['timestamp_ns']:3}, 'slam_test', 1_000_000_000, 2)
        self.assertEqual(raw['acceleration'][0][1:4], [.1, -9.81, .3])
        self.assertEqual(raw['gyro'][0][1:4], [.01, -.02, .03])
        self.assertAlmostEqual(raw['acceleration'][0][0], 2.01)
        self.assertAlmostEqual(raw['gyro'][0][0], 2.005)
        self.assertEqual(raw['gyro'][0][4:], ['slam_test:3', '1005000000'])

    def test_reused_gyro_is_not_reported_as_another_sensor_measurement(self):
        events = [dict(timestamp_ns=t, gyro_timestamp_ns=5,
                       acceleration=[1, 2, 3], gyro=[4, 5, 6]) for t in [10, 20]]
        raw = raw_imu_streams(events, {20:3}, 'slam_test', 0, 0)
        self.assertEqual(len(raw['acceleration']), 2)
        self.assertEqual(len(raw['gyro']), 1)
        self.assertEqual(raw['gyro'][0][4], 'slam_test:3')

    def test_missing_raw_gyro_timestamp_is_not_replaced_with_accel_timestamp(self):
        raw = raw_imu_streams([dict(timestamp_ns=10, acceleration=[1, 2, 3], gyro=[4, 5, 6])],
                              {}, 'slam_test', 0, 0)
        self.assertEqual(len(raw['acceleration']), 1)
        self.assertEqual(raw['gyro'], [])

    def test_unanchored_raw_imu_is_kept_and_restarted_process_clocks_stay_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i in [1, 2]:
                process = root/('slam_0'+str(i))
                process.mkdir()
                event = dict(kind='imu_acquire', timestamp_ns=1_000_000_000,
                    gyro_timestamp_ns=995_000_000, monotonic_ns=i*10_000_000_000,
                    acceleration=[i, -9.81, 0], gyro=[0, .1, .2])
                (process/'events.jsonl').write_text(json.dumps(event)+'\n')
            result = read(root, root)
            self.assertEqual(result['points'], [])
            self.assertEqual(len(result['raw_imu']['acceleration']), 2)
            np.testing.assert_allclose([p[0] for p in result['raw_imu']['acceleration']], [0, 10])
            self.assertEqual(result['raw_imu']['acceleration'][1][1], 2)
            self.assertTrue(Path(result['raw_imu_csv']).is_file())


if __name__ == '__main__':
    unittest.main()
