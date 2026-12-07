"""Height diagnostic startup/restart/shutdown wiring; prohibit hardware processes."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import task_nav_scheduler as scheduler


class OptionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.cfg = scheduler.load_config(str(ROOT/'config/task_nav_finally3.yaml'))
        self.cfg['task_points'] = [(1, 0, 2)]

    def make_scheduler(self, enabled=True):
        s = scheduler.TaskNavScheduler(copy.deepcopy(self.cfg), SimpleNamespace(imu_height_diag=enabled))
        s.log_dir = self.directory
        s.log = Mock()
        s.slam_sched_file = str(self.directory/'slam.log')
        return s

    def test_disabled_option_never_builds_or_creates_diagnostic_directory(self):
        # Automatic initialization/guarding also needs telemetry; truly disabling
        # diagnostics means disabling those dependent features as well.
        self.cfg['imu_init_turn']['enabled']=False
        self.cfg['visual_guard']['enabled']=False
        s = self.make_scheduler(False)
        with patch.object(scheduler.subprocess, 'run', side_effect=AssertionError('unexpected subprocess')):
            s._prepare_imu_height()
            s._finish_imu_height()
        self.assertIsNone(s.imu_height_dir)
        self.assertEqual(s._imu_height_environment({'A': 'B'}), {'A': 'B'})

    def test_guard_retains_required_telemetry_when_cli_plot_option_is_absent(self):
        s=self.make_scheduler(False)
        self.assertTrue(s.imu_height_enabled)
        with patch.object(scheduler.subprocess,'run') as prepare:
            s._prepare_imu_height()
        prepare.assert_called_once()
        self.assertEqual(s._imu_height_environment({})['CUVSLAM_VISUAL_GUARD'],'1')

    def test_prepare_creates_unique_run_directories_and_passes_environment(self):
        directories = []
        with patch.object(scheduler.subprocess, 'run') as execute:
            for _ in range(2):
                s = self.make_scheduler()
                s._prepare_imu_height()
                directories.append(s.imu_height_dir)
                self.assertEqual(s._imu_height_environment({})['CUVSLAM_IMU_HEIGHT_DIR'], str(s.imu_height_dir))
                self.assertEqual(json.loads((s.imu_height_dir/'navigation.json').read_text())['ref_map'], self.cfg['ref_map'])
            self.assertEqual(execute.call_count, 2)
        self.assertNotEqual(*directories)

    def test_restart_retains_flag_and_diagnostic_root(self):
        s = self.make_scheduler()
        s.imu_height_dir = self.directory/'run'
        child = Mock()
        s._cancel_plan = Mock()
        with patch.object(scheduler, 'ChildProc', return_value=child) as ctor, \
             patch.object(scheduler.threading, 'Thread'), \
             patch.object(scheduler, 'open_viewer_window', return_value=False):
            s._restart_slam()
        self.assertIn('--imu-height-diag', ctor.call_args.args[1])
        self.assertEqual(ctor.call_args.args[3]['CUVSLAM_IMU_HEIGHT_DIR'], str(s.imu_height_dir))
        child.start.assert_called_once()

    def test_no_report_while_slam_process_is_alive(self):
        s = self.make_scheduler()
        s.imu_height_dir = self.directory
        s.slam = SimpleNamespace(alive=lambda:True)
        with patch.object(scheduler.subprocess, 'run', side_effect=AssertionError('report before cleanup')):
            s._finish_imu_height()

    def test_report_after_exit_uses_system_plot_environment(self):
        s = self.make_scheduler()
        s.imu_height_dir = self.directory
        s.slam = SimpleNamespace(alive=lambda:False)
        s.nav_exited = True
        with patch.object(scheduler.subprocess, 'run') as execute:
            s._finish_imu_height()
            s._finish_imu_height()
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(execute.call_args.kwargs['env']['PYTHONNOUSERSITE'], '1')
        self.assertEqual(execute.call_args.kwargs['env']['OPENBLAS_NUM_THREADS'], '1')

    def test_xyz_option_enables_shadow_capture_and_six_plot_report(self):
        s = scheduler.TaskNavScheduler(copy.deepcopy(self.cfg), SimpleNamespace(xyz_motion_diag=True))
        s.log = Mock()
        s.imu_height_dir = self.directory
        s.slam = SimpleNamespace(alive=lambda:False)
        s.nav_exited = True
        self.assertTrue(s.imu_height_enabled)
        self.assertEqual(s._imu_height_environment({})['CUVSLAM_XYZ_MOTION'], '1')
        with patch.object(scheduler.subprocess, 'run') as execute:
            s._finish_imu_height()
        command = execute.call_args.args[0]
        self.assertTrue(command[2].endswith('xyz_motion_dashboard.py'))
        self.assertIn('--output', command)
        self.assertTrue(command[-1].endswith('XYZ位移对照.html'))


if __name__ == '__main__':
    unittest.main()
