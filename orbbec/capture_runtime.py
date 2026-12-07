"""Capture adapters around the existing diagnostic flow; no navigation/control process."""
import ctypes
import gc
import math
from pathlib import Path
import shutil
import threading
import time

import numpy as np

from capture_dataset import DatasetWriter, atomic_json


def plain(x):
    if x is None or isinstance(x, (str, bool, int)):
        return x
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else str(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if hasattr(x, 'rotation') and hasattr(x, 'translation'):
        return dict(rotation_xyzw=plain(x.rotation), translation_m=plain(x.translation))
    return str(x)


def fields(obj, names):
    result = {}
    for name in names:
        try:
            result[name] = plain(getattr(obj, name))
        except AttributeError:
            pass
    return result


def rig_data(rig):
    return dict(cameras=[dict(**fields(c, ('focal', 'principal', 'size', 'rig_from_camera', 'border_top',
                       'border_bottom', 'border_left', 'border_right')),
                       distortion=fields(c.distortion, ('model', 'parameters'))) for c in rig.cameras],
                imus=[fields(i, ('rig_from_imu', 'frequency', 'gyroscope_noise_density', 'gyroscope_random_walk',
                                'accelerometer_noise_density', 'accelerometer_random_walk')) for i in rig.imus])


class NativeSnapshot:
    def __init__(self, library):
        self.api = ctypes.PyDLL(str(library))
        self.api.cuvslam_capture_snapshot_abi.restype = ctypes.c_int
        if self.api.cuvslam_capture_snapshot_abi() != 1:
            raise RuntimeError('采集库不支持 SBA 快照，禁止以缺少第三部分的数据开始测试')
        self.api.cuvslam_capture_context.argtypes = [ctypes.c_int64, ctypes.c_int64]
        self.api.cuvslam_capture_context.restype = None
        self.api.cuvslam_capture_flush.restype = ctypes.c_int

    def context(self, tracker, timestamp):
        self.api.cuvslam_capture_context(tracker, timestamp)

    def flush(self):
        # Native writer does not need Python GIL.
        return self.api.cuvslam_capture_flush()


class LoggedOdometry:
    def __init__(self, original, manager, tracker_id):
        self.original, self.manager, self.tracker_id = original, manager, tracker_id
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.original, name)

    def register_imu_measurement(self, sensor_index, measurement):
        self.manager.check()
        self.manager.writer.emit('api_imu', tracker_id=self.tracker_id, sensor_index=sensor_index,
            timestamp_ns=int(measurement.timestamp_ns),
            acceleration=plain(measurement.linear_accelerations), gyro=plain(measurement.angular_velocities))
        return self.original.register_imu_measurement(sensor_index, measurement)

    def track(self, timestamp, images, *args, **kwargs):
        self.manager.check()
        self.calls += 1
        call_id = f'{self.tracker_id}:{self.calls}'
        internals = kwargs.get('internals', args[2] if len(args) >= 3 else None)
        record_start = time.monotonic_ns()
        self.manager.writer.emit('api_track_begin', tracker_id=self.tracker_id, call_id=call_id,
            timestamp_ns=int(timestamp), images=images,
            internals=fields(internals, ('num_desired_tracks',)) if internals is not None else None)
        record_ns = time.monotonic_ns()-record_start
        self.manager.native.context(self.tracker_id, int(timestamp))
        wall, cpu = time.monotonic_ns(), time.thread_time_ns()
        try:
            result = self.original.track(timestamp, images, *args, **kwargs)
        except BaseException as exc:
            self.manager.writer.emit('api_track_end', tracker_id=self.tracker_id, call_id=call_id,
                timestamp_ns=int(timestamp), error=repr(exc), wall_ns=time.monotonic_ns()-wall,
                cpu_ns=time.thread_time_ns()-cpu)
            raise
        else:
            pose = result.world_from_rig
            self.manager.writer.emit('api_track_end', tracker_id=self.tracker_id, call_id=call_id,
                timestamp_ns=int(timestamp), wall_ns=time.monotonic_ns()-wall,
                cpu_ns=time.thread_time_ns()-cpu, input_record_ns=record_ns, pose=plain(pose.pose) if pose else None)
            return result
        finally:
            self.manager.native.context(-1, -1)


class LoggedTracker:
    def __init__(self, original, manager, tracker_id):
        self.original, self.manager, self.tracker_id = original, manager, tracker_id
        original.odom = LoggedOdometry(original.odom, manager, tracker_id)

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __del__(self):
        manager = self.__dict__.get('manager')
        if manager is not None and not manager.closed:
            try:
                manager.writer.emit('tracker_release', tracker_id=self.tracker_id)
            except Exception:
                pass

    def localize_in_map(self, folder_name, timestamp, guess_pose, images, settings, start_cb=None, finish_cb=None):
        self.manager.writer.emit('api_localize_begin', tracker_id=self.tracker_id,
            map_path=str(folder_name), timestamp_ns=int(timestamp), guess=plain(guess_pose), images=images,
            settings=fields(settings, ('horizontal_search_radius', 'vertical_search_radius', 'horizontal_step',
                                      'vertical_step', 'angular_step')))
        def finished(pose, error):
            self.manager.writer.emit('api_localize_result', tracker_id=self.tracker_id,
                                     timestamp_ns=int(timestamp), pose=plain(pose), error=plain(error))
            if finish_cb:
                finish_cb(pose, error)
        try:
            result = self.original.localize_in_map(folder_name, timestamp, guess_pose, images, settings,
                                                    start_cb, finished)
            self.manager.writer.emit('api_localize_end', tracker_id=self.tracker_id, result=plain(result))
            return result
        except BaseException as exc:
            self.manager.writer.emit('api_localize_end', tracker_id=self.tracker_id, error=repr(exc))
            raise


class LoggedPipeline:
    def __init__(self, original, manager, role):
        self.original, self.manager, self.role = original, manager, role
        self.started = False

    def __getattr__(self, name):
        return getattr(self.original, name)

    def start(self, config):
        self.manager.check()
        if self.role == 'ir':
            self.manager.end_segment()
            self.manager.begin_segment('ir_and_imu')
        self.original.start(config)
        self.started = True
        self.manager.writer.emit('pipeline_start', role=self.role, segment=self.manager.segment)

    def stop(self):
        if self.started:
            self.started = False
            try:
                self.original.stop()
            finally:
                self.manager.writer.emit('pipeline_stop', role=self.role, segment=self.manager.segment)
                if self.role == 'ir':
                    self.manager.end_segment()
                    if any(p.role == 'imu' and p.started for p in self.manager.pipelines):
                        # Keep native IMU recording during the intentional IR stop/reconfigure gap.
                        self.manager.begin_segment('switch_imu')

    def wait_for_frames(self, timeout):
        self.manager.check()
        frames = self.original.wait_for_frames(timeout)
        if frames is None:
            return None
        sensor = self.manager.sdk.OBFrameType
        names = ('LEFT_IR_FRAME', 'RIGHT_IR_FRAME') if self.role == 'ir' else ('ACCEL_FRAME', 'GYRO_FRAME')
        samples = []
        for name in names:
            frame = frames.get_frame(getattr(sensor, name))
            if frame is None:
                continue
            value = dict(sensor=name, timestamp_ns=int(frame.get_timestamp_us())*1000)
            try:
                value['frame_index'] = int(frame.get_index())
            except AttributeError:
                pass
            if self.role == 'imu':
                frame = frame.as_accel_frame() if name == 'ACCEL_FRAME' else frame.as_gyro_frame()
                value['xyz'] = [frame.get_x(), frame.get_y(), frame.get_z()]
                profile = frame.get_stream_profile()
                profile = (profile.as_accel_stream_profile() if name == 'ACCEL_FRAME'
                           else profile.as_gyro_stream_profile())
                value['sample_rate'] = str(profile.get_sample_rate())
                value['full_scale_range'] = str(profile.get_full_scale_range())
            else:
                frame = frame.as_video_frame()
                value.update(width=frame.get_width(), height=frame.get_height(), format=str(frame.get_format()))
                value['fps'] = frame.get_stream_profile().as_video_stream_profile().get_fps()
            samples.append(value)
        self.manager.writer.emit('sensor_observed', role=self.role, segment=self.manager.segment, samples=samples)
        return frames


class CaptureManager:
    def __init__(self, directory, sdk, native):
        self.directory, self.sdk, self.native = Path(directory), sdk, native
        self.writer = DatasetWriter(directory)
        self.context = self.device = self.recorder = None
        self.pipelines = []
        self.segment = -1
        self.tracker_count = 0
        self.closed = False
        (self.directory/'raw').mkdir(exist_ok=True)

    def check(self):
        self.writer.check()

    def open_pipeline(self, serial):
        if not serial:
            raise RuntimeError('采集必须指定相机串号，禁止默认打开两台相机中的任意一台')
        if self.device is None:
            self.context = self.sdk.Context()
            self.device = self.context.query_devices().get_device_by_serial_number(serial)
            if self.device is None:
                raise RuntimeError('未找到采集相机：'+serial)
            info = self.device.get_device_info()
            actual = info.get_serial_number()
            if actual != serial:
                raise RuntimeError(f'相机身份不匹配：{actual} != {serial}')
            metadata = dict(serial=actual)
            for name in ('get_name', 'get_firmware_version', 'get_hardware_version'):
                try:
                    metadata[name.removeprefix('get_')] = getattr(info, name)()
                except AttributeError:
                    pass
            atomic_json(self.directory/'device.json', metadata)
        role = 'ir' if not self.pipelines else 'imu'
        if len(self.pipelines) >= 2:
            raise RuntimeError('出现意外的第三个相机流水线，停止采集')
        result = LoggedPipeline(self.sdk.Pipeline(self.device), self, role)
        self.pipelines.append(result)
        return result

    def begin_segment(self, kind='ir_and_imu'):
        if self.recorder is not None:
            raise RuntimeError('旧录制段尚未关闭')
        self.segment += 1
        path = self.directory/'raw'/f'segment_{self.segment:04d}.bag'
        # One native recorder for the same physical Device shared by both pipelines.
        self.recorder = self.sdk.RecordDevice(self.device, str(path), False)
        self.writer.emit('raw_segment_start', segment=self.segment, file=str(path.relative_to(self.directory)),
                         compression=False, stage=kind)

    def end_segment(self):
        if self.recorder is not None:
            recorder, self.recorder = self.recorder, None
            recorder.pause()
            del recorder  # CPython releases the SDK recorder and closes the bag.
            self.writer.emit('raw_segment_end', segment=self.segment)

    def tracker(self, original_factory, kind, rig, *args, **kwargs):
        self.check()
        original = original_factory(rig, *args, **kwargs)
        self.tracker_count += 1
        tracker_id = self.tracker_count
        data = rig_data(rig)
        atomic_json(self.directory/f'tracker_{tracker_id:04d}.json',
                    dict(tracker_id=tracker_id, kind=kind, segment=self.segment, rig=data,
                         travel_slam=kwargs.get('slam', True)))
        self.writer.emit('tracker_create', tracker_id=tracker_id, stage=kind, segment=self.segment, rig=data)
        return LoggedTracker(original, self, tracker_id)

    def close(self):
        if self.closed:
            return
        self.closed = True
        errors = []
        for pipeline in reversed(self.pipelines):
            try:
                pipeline.stop()
            except Exception as exc:
                errors.append(repr(exc))
        try:
            self.end_segment()
        except Exception as exc:
            errors.append(repr(exc))
        try:
            self.writer.emit('capture_end', cleanup_errors=errors)
        except Exception as exc:
            errors.append(repr(exc))
        native_rc = 1
        try:
            native_rc = self.native.flush()
        except Exception as exc:
            errors.append(repr(exc))
        finally:
            self.writer.close()
            self.pipelines.clear()
            self.device = self.context = None
            gc.collect()
        atomic_json(self.directory/'runtime_status.json', dict(cleanup_errors=errors, native_flush_rc=native_rc))


def install(diag, manager):
    diag.open_camera_pipeline = manager.open_pipeline
    atomic_json(manager.directory/'settings.json', dict(odometry=plain(diag._odometry_settings()),
        slam_sync_mode=diag.SLAM_SYNC_MODE, loop_closure_throttling_ms=diag.LOOP_CLOSURE_THROTTLING_MS,
        planar_constraints=diag.PLANAR_CONSTRAINTS, num_desired_tracks=diag.NUM_DESIRED_TRACKS,
        imu_frequency=diag.IMU_FREQUENCY, imu_queue_max_size=diag.IMU_QUEUE_MAX_SIZE,
        imu_accelerometer_noise_density=diag.IMU_ACCELEROMETER_NOISE_DENSITY,
        imu_accelerometer_random_walk=diag.IMU_ACCELEROMETER_RANDOM_WALK,
        imu_gyroscope_noise_density=diag.IMU_GYROSCOPE_NOISE_DENSITY,
        imu_gyroscope_random_walk=diag.IMU_GYROSCOPE_RANDOM_WALK))
    original_calibration = diag.get_stereo_calibration
    def calibration(pipeline):
        value = original_calibration(pipeline)
        raw = {name: fields(value[name], ('fx', 'fy', 'cx', 'cy', 'width', 'height'))
               for name in ('left_intrinsic', 'right_intrinsic')}
        raw['right_extrinsic'] = fields(value['right_extrinsic'], ('rot', 'transform'))
        atomic_json(manager.directory/f'raw/calibration_{manager.segment:04d}.json', raw)
        manager.writer.emit('calibration', segment=manager.segment, values=raw)
        return value
    diag.get_stereo_calibration = calibration
    for name, kind in (('make_travel_tracker', 'travel'), ('make_localize_tracker', 'localize')):
        original = getattr(diag, name)
        setattr(diag, name, lambda rig, *a, _f=original, _k=kind, **kw: manager.tracker(_f, _k, rig, *a, **kw))
    original_emit, original_file = diag.sched_emit, diag.sched_emit_file
    def emit(message, original):
        manager.writer.emit('flow_event', message=message)
        original(message)
    diag.sched_emit = lambda message: emit(message, original_emit)
    diag.sched_emit_file = lambda message: emit(message, original_file)
    diag.save_last_pose = lambda pose, name: manager.writer.emit('anchor_pose', map=name, pose=plain(pose))
    original_stdin = diag.stdin_reader
    def stdin_reader(commands, stop_event, cancelled):
        class CommandQueue:
            def put(self, command, *a, **kw):
                manager.writer.emit('operator_command', command=command)
                return commands.put(command, *a, **kw)
        class CancelEvent:
            def set(self):
                manager.writer.emit('operator_command', command='cancel')
                cancelled.set()
        return original_stdin(CommandQueue(), stop_event, CancelEvent() if cancelled is not None else None)
    diag.stdin_reader = stdin_reader
