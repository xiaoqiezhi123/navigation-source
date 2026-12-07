"""Buffered scalar diagnostics; never changes tracker inputs or returned poses."""
import ctypes
import json
import math
import os
from pathlib import Path
import queue
import threading
import time

INT_FIELDS = ('abi tracker_id timestamp_ns previous_timestamp_ns state_before state_after '
              'pnp integrated success observations gravity_valid_before gravity_valid_after '
              'init_attempts init_success sample_count samples_saved samples_omitted feedback_valid').split()
PROGRESS_FIELDS = 'init_keyframes init_required_keyframes init_span_ns init_required_span_ns init_clear_reason'.split()
ARRAY_FIELDS = dict(previous_position=3, previous_rotation=9, previous_velocity=3,
    previous_acc_bias=3, previous_gyro_bias=3, original_acc_bias=3, original_gyro_bias=3,
    delta_position=3, delta_velocity=3, delta_rotation=9, gravity_before=3, gravity_after=3,
    pnp_position=3, pnp_velocity=3, output_position=3, output_rotation=9, output_velocity=3,
    output_acc_bias=3, output_gyro_bias=3, feedback_acc_bias=3, feedback_gyro_bias=3)


class Sample(ctypes.Structure):
    _fields_ = [('timestamp_ns', ctypes.c_int64), ('acceleration', ctypes.c_double*3),
                ('gyro', ctypes.c_double*3), ('dt_s', ctypes.c_double)]


class Record(ctypes.Structure):
    _fields_ = ([(name, ctypes.c_int64) for name in INT_FIELDS]
        + [('dt_s', ctypes.c_double), ('event_ms', ctypes.c_double)]
        + [(name, ctypes.c_double*count) for name, count in ARRAY_FIELDS.items()]
        + [('fallback_dt_s', ctypes.c_double), ('fallback_position', ctypes.c_double*3),
           ('fallback_velocity', ctypes.c_double*3), ('samples', Sample*512)]
        + [(name, ctypes.c_int64) for name in PROGRESS_FIELDS])


class XYZRecord(ctypes.Structure):
    _fields_ = ([(name, ctypes.c_int64) for name in
        ['abi', 'tracker_id', 'timestamp_ns', 'visual_valid', 'visual_source', 'visual_attempted']]
        + [('visual_position', ctypes.c_double*3), ('visual_rotation', ctypes.c_double*9),
           ('visual_wall_ms', ctypes.c_double)])


FACTOR_ARRAYS = dict(prior_position=3, prior_rotation=9,
    prior_posterior_position=3, prior_posterior_rotation=9,
    inertial_pnp_position=3, inertial_pnp_rotation=9)


class FactorRecord(ctypes.Structure):
    _fields_ = ([(name, ctypes.c_int64) for name in
        ['abi', 'tracker_id', 'timestamp_ns', 'prior_valid', 'inertial_pnp_valid']]
        + [(name, ctypes.c_double*count) for name, count in FACTOR_ARRAYS.items()])


GUARD_INTS = 'abi tracker_id timestamp_ns mode imu_ready source reason recovery_count bootstrap_token reference_timestamp_ns'.split()
GUARD_FLOATS = ['visual_speed','visual_omega','propagation_s','imu_speed','imu_omega','imu_exceed_s']
class GuardRecord(ctypes.Structure):
    _fields_ = [(name,ctypes.c_int64) for name in GUARD_INTS]+[(name,ctypes.c_double) for name in GUARD_FLOATS]


class BootstrapRecord(ctypes.Structure):
    _fields_ = [(name,ctypes.c_int64) for name in ['abi','tracker_id','request_id','source']]+[(name,ctypes.c_double*3) for name in ['gyro_bias','acc_bias','gravity_body']]


def plain(value):
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if hasattr(value, 'tolist'):
        return plain(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def pose_data(pose):
    return dict(position=plain(list(pose.translation)), rotation_xyzw=plain(list(pose.rotation)))


class Native:
    def __init__(self, library):
        library = Path(library).resolve()
        mappings = [line for line in Path('/proc/self/maps').read_text().splitlines() if 'libcuvslam.so' in line]
        if not mappings or any(str(library) not in line for line in mappings):
            raise RuntimeError('实际加载库不是本轮独立 IMU 诊断库')
        self.api = ctypes.PyDLL(str(library))
        self.api.cuvslam_height_abi.restype = ctypes.c_int
        self.api.cuvslam_height_record_size.restype = ctypes.c_int
        if self.api.cuvslam_height_abi() != 1 or self.api.cuvslam_height_record_size() != ctypes.sizeof(Record):
            raise RuntimeError('IMU 诊断记录 ABI 不匹配')
        self.api.cuvslam_height_context.argtypes = [ctypes.c_int64]
        self.api.cuvslam_height_context.restype = None
        self.api.cuvslam_height_read.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.api.cuvslam_height_read.restype = ctypes.c_int
        self.init_detail=hasattr(self.api,'cuvslam_init_diagnostics_read')
        if self.init_detail:
            from init_diagnostics import InitRecord
            self.api.cuvslam_init_diagnostics_size.restype=ctypes.c_int
            if self.api.cuvslam_init_diagnostics_size()!=ctypes.sizeof(InitRecord):
                raise RuntimeError('初始化详细诊断ABI不匹配')
            self.api.cuvslam_init_diagnostics_read.argtypes=[ctypes.c_void_p,ctypes.c_int]
            self.api.cuvslam_init_diagnostics_read.restype=ctypes.c_int
        self.xyz = hasattr(self.api, 'cuvslam_xyz_read')
        if self.xyz:
            self.api.cuvslam_xyz_record_size.restype = ctypes.c_int
            if self.api.cuvslam_xyz_record_size() != ctypes.sizeof(XYZRecord):
                raise RuntimeError('XYZ诊断记录ABI不匹配')
            self.api.cuvslam_xyz_read.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.api.cuvslam_xyz_read.restype = ctypes.c_int
        self.factors = hasattr(self.api, 'cuvslam_factor_read')
        if self.factors:
            self.api.cuvslam_factor_record_size.restype = ctypes.c_int
            if self.api.cuvslam_factor_record_size() != ctypes.sizeof(FactorRecord):
                raise RuntimeError('四项诊断记录ABI不匹配')
            self.api.cuvslam_factor_read.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.api.cuvslam_factor_read.restype = ctypes.c_int
        self.guard = hasattr(self.api,'cuvslam_guard_read')
        if self.guard:
            self.api.cuvslam_guard_record_size.restype = ctypes.c_int
            if self.api.cuvslam_guard_record_size()!=ctypes.sizeof(GuardRecord):
                raise RuntimeError('导航保护记录ABI不匹配')
            self.api.cuvslam_guard_read.argtypes = [ctypes.c_void_p,ctypes.c_int]
            self.api.cuvslam_guard_read.restype = ctypes.c_int
            self.api.cuvslam_guard_context.argtypes = [ctypes.c_int64,ctypes.c_int]
            self.api.cuvslam_guard_context.restype = None
            self.api.cuvslam_guard_bootstrap.argtypes = [ctypes.c_void_p,ctypes.c_int]
            self.api.cuvslam_guard_bootstrap.restype = ctypes.c_int

    def context(self, tracker_id, role='travel'):
        self.api.cuvslam_height_context(tracker_id)
        if self.guard:
            self.api.cuvslam_guard_context(tracker_id,int(role=='travel'))

    def tracker_context(self, tracker_id, role):
        self.context(tracker_id,role)

    def bootstrap(self, request):
        if not self.guard:
            raise RuntimeError('当前库没有原生初始化恢复入口')
        row=BootstrapRecord(abi=1,tracker_id=request['tracker_id'],request_id=request['request_id'],source=request['source'])
        for name in ['gyro_bias','acc_bias','gravity_body']:
            setattr(row,name,(ctypes.c_double*3)(*request[name]))
        if not self.api.cuvslam_guard_bootstrap(ctypes.byref(row),ctypes.sizeof(row)):
            raise RuntimeError('原生初始化请求被拒绝')

    def read(self):
        record = Record()
        if not self.api.cuvslam_height_read(ctypes.byref(record), ctypes.sizeof(record)):
            raise RuntimeError('该帧未取得 native IMU 诊断记录')
        result = {name: int(getattr(record, name)) for name in [*INT_FIELDS, *PROGRESS_FIELDS]}
        for name in ['dt_s', 'event_ms', 'fallback_dt_s']:
            result[name] = float(getattr(record, name))
        for name in [*ARRAY_FIELDS, 'fallback_position', 'fallback_velocity']:
            result[name] = list(getattr(record, name))
        result['samples'] = [[int(s.timestamp_ns), *s.acceleration, *s.gyro, s.dt_s]
                             for s in record.samples[:record.samples_saved]]
        if self.xyz:
            extra = XYZRecord()
            if self.api.cuvslam_xyz_read(ctypes.byref(extra), ctypes.sizeof(extra)):
                if extra.timestamp_ns != record.timestamp_ns or extra.tracker_id != record.tracker_id:
                    raise RuntimeError('XYZ记录与当前融合帧不一致')
                for name in ['visual_valid', 'visual_source', 'visual_attempted']:
                    result[name] = int(getattr(extra, name))
                result['visual_position'] = list(extra.visual_position) if extra.visual_valid else None
                result['visual_rotation'] = list(extra.visual_rotation) if extra.visual_valid else None
                result['visual_wall_ms'] = float(extra.visual_wall_ms)
        if self.factors:
            extra = FactorRecord()
            if self.api.cuvslam_factor_read(ctypes.byref(extra), ctypes.sizeof(extra)):
                if (extra.abi != 1 or extra.timestamp_ns != record.timestamp_ns
                        or extra.tracker_id != record.tracker_id):
                    raise RuntimeError('四项诊断记录与当前融合帧不一致')
                for name in ['prior_valid', 'inertial_pnp_valid']:
                    result[name] = int(getattr(extra, name))
                for name in FACTOR_ARRAYS:
                    valid = extra.inertial_pnp_valid if name.startswith('inertial_pnp_') else extra.prior_valid
                    result[name] = list(getattr(extra, name)) if valid else None
        if self.guard:
            extra=GuardRecord()
            if self.api.cuvslam_guard_read(ctypes.byref(extra),ctypes.sizeof(extra)) and extra.abi==1:
                if extra.timestamp_ns!=record.timestamp_ns or extra.tracker_id!=record.tracker_id:
                    raise RuntimeError('导航保护记录与当前帧不一致')
                for name in GUARD_INTS[3:]:
                    result['guard_'+name]=int(getattr(extra,name))
                for name in GUARD_FLOATS:
                    value=float(getattr(extra,name))
                    result['guard_'+name]=value if math.isfinite(value) else None
        if self.init_detail:
            from init_diagnostics import read_native
            detail=read_native(self.api)
            if detail['tracker_id']!=record.tracker_id or detail['timestamp_ns']!=record.timestamp_ns:
                raise RuntimeError('初始化详细诊断与当前帧不匹配')
            if record.state_before!=2 or record.state_after!=2 or detail['callback_entered']:
                result['init_detail']=detail
        return result


class Session:
    def __init__(self, directory, native, max_queue=16384):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.native = native
        self.queue = queue.Queue(maxsize=max_queue)
        self.stop = threading.Event()
        self.closed = False
        self.dropped = self.written = self.tracker_count = 0
        self.error = None
        self.by_timestamp = {}
        self.stream = (self.directory/'events.jsonl').open('x', encoding='utf-8', buffering=1024*1024)
        from nav_guard_runtime import Feedback
        self.feedback = Feedback(self.directory,os.environ.get('CUVSLAM_IMU_CACHE_DIR'),
                                 os.environ.get('CUVSLAM_CAMERA_SERIAL','unknown'),
                                 authorize_bootstrap=self.bootstrap_authorized,async_publish=True)
        self.last_guard_mode = None
        self.worker = threading.Thread(target=self._write, name='imu-height-log', daemon=True)
        self.worker.start()
        self.emit('session_start', schema='cuvslam.imu_height.v1',
            xyz_visual_enabled=os.environ.get('CUVSLAM_XYZ_MOTION') == '1',
            fixed_height_normal_map=[0, -1, 0],
            visual_guard_enabled=os.environ.get('CUVSLAM_VISUAL_GUARD')=='1',
            note='高度=-地图Y；a_h_mean来自实际预积分；视觉保护开关开启时原生拒绝异常视觉帧并执行受限IMU传播')

    def emit(self, kind, **data):
        if self.closed or self.error:
            self.dropped += 1
            return
        row = dict(kind=kind, monotonic_ns=time.monotonic_ns(), wall_time_ns=time.time_ns(), **data)
        try:
            self.queue.put_nowait(row)
        except queue.Full:
            self.dropped += 1

    def _write(self):
        last_flush = time.monotonic()
        try:
            while not self.stop.is_set() or not self.queue.empty():
                try:
                    row = self.queue.get(timeout=.1)
                except queue.Empty:
                    row = None
                if row is not None:
                    self.stream.write(json.dumps(plain(row), ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
                    self.written += 1
                if time.monotonic()-last_flush >= .25:
                    self.stream.flush()
                    last_flush = time.monotonic()
        except Exception as exc:
            self.error = repr(exc)
        finally:
            self.stream.close()

    def wrap(self, tracker, role, rig):
        self.tracker_count += 1
        tracker_id = self.tracker_count
        calibration = []
        for imu in rig.imus:
            item = dict(rig_from_imu=pose_data(imu.rig_from_imu))
            for field in ['frequency', 'gyroscope_noise_density', 'gyroscope_random_walk',
                          'accelerometer_noise_density', 'accelerometer_random_walk']:
                item[field] = float(getattr(imu, field))
            calibration.append(item)
        self.emit('tracker_create', tracker_id=tracker_id, role=role, imu_calibration=calibration)
        if role=='travel':
            self.feedback.set_tracker(tracker_id,calibration[0]['rig_from_imu'],calibration[0]['frequency'])
        return LoggedTracker(tracker, self, tracker_id, role)

    def acquired(self, timestamp_ns, gyro_timestamp_ns, acceleration, gyro):
        self.feedback.acquired(timestamp_ns,gyro_timestamp_ns,acceleration,gyro)
        self.emit('imu_acquire', timestamp_ns=int(timestamp_ns), gyro_timestamp_ns=int(gyro_timestamp_ns),
                  acceleration=list(acceleration), gyro=list(gyro))

    def anchor(self, pose, generation):
        self.feedback.anchor(pose_data(pose),generation)
        self.emit('anchor', generation=int(generation), **pose_data(pose))

    def bootstrap_authorized(self, token):
        # A velocity-owner lease proves the scheduler completed the zero-command
        # handoff. A terminal command alone must never reset moving velocity.
        path=self.directory.parent/'turn_control/owner.json'
        try:
            owner=json.loads(path.read_text())
        except (OSError,ValueError):
            return False
        now=time.monotonic_ns()
        if (owner.get('token')!=token or not owner.get('zero_command') or now-owner.get('client_ns',0)>2_000_000_000
                or (owner.get('remote') and now-owner.get('server_ns',0)>2_000_000_000)):
            return False
        return True

    def request_bootstrap(self, token, source='auto'):
        self.feedback.request_bootstrap(token,source)

    def published(self, timestamp_ns, pose, generation, anchored=True):
        if anchored:
            self.feedback.published(pose_data(pose),int(timestamp_ns))
        self.emit('publish', timestamp_ns=int(timestamp_ns), generation=int(generation),
                  tracker_id=self.by_timestamp.get(int(timestamp_ns)), anchored=bool(anchored), **pose_data(pose))

    def close(self):
        if self.closed:
            return
        self.feedback.close()
        self.emit('session_stop')
        self.closed = True
        self.stop.set()
        self.worker.join(timeout=3)
        status = dict(schema=1, closed=not self.worker.is_alive(), written=self.written,
                      dropped=self.dropped, error=self.error, trackers=self.tracker_count,
                      feedback_error=self.feedback.publish_error,
                      finished_ns=time.time_ns())
        path = self.directory/'status.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2)+'\n')
        temporary.replace(path)
        print(f'[IMU高度] 日志已保存：{self.directory}；记录={self.written}，丢失={self.dropped}，错误={self.error}', flush=True)


class LoggedTracker:
    def __init__(self, original, session, tracker_id, role):
        self.original, self.session, self.tracker_id, self.role = original, session, tracker_id, role
        self.last_init_progress_ns = 0
        self.last_init_clear_reason = 0
        self.last_imu_report_ns = 0
        from init_diagnostics import InitReporter
        self.init_reporter=InitReporter()
        self.registered_since_frame=0
        self.registered_first_ns=None
        self.registered_last_ns=None
        self.registration_total=0

    def __getattr__(self, name):
        return getattr(self.original, name)

    def register_imu_measurement(self, sensor_index, measurement):
        result = self.original.register_imu_measurement(sensor_index, measurement)
        self.registered_since_frame+=1;self.registration_total+=1
        if self.registered_first_ns is None:self.registered_first_ns=int(measurement.timestamp_ns)
        self.registered_last_ns=int(measurement.timestamp_ns)
        self.session.emit('imu_register', tracker_id=self.tracker_id, sensor_index=int(sensor_index),
            timestamp_ns=int(measurement.timestamp_ns), acceleration=list(measurement.linear_accelerations),
            gyro=list(measurement.angular_velocities))
        return result

    def track(self, timestamp, images, *args, **kwargs):
        if hasattr(self.session.native,'tracker_context'):
            self.session.native.tracker_context(self.tracker_id,self.role)
        else:
            self.session.native.context(self.tracker_id)
        feedback=getattr(self.session,'feedback',None)
        started = time.monotonic_ns()
        cpu = time.thread_time_ns()
        try:
            if self.role=='travel' and feedback:
                request=feedback.take_request(self.tracker_id)
                if request:
                    self.session.native.bootstrap(request)
            result = self.original.track(timestamp, images, *args, **kwargs)
        except BaseException as exc:
            self.session.emit('track_exception', tracker_id=self.tracker_id,
                              timestamp_ns=int(timestamp), error=repr(exc))
            raise
        else:
            wall_ms = (time.monotonic_ns()-started)/1e6
            cpu_ms = (time.thread_time_ns()-cpu)/1e6
            snapshot_started = time.monotonic_ns()
            try:
                record = self.session.native.read()
                if record['timestamp_ns'] != int(timestamp) or record['tracker_id'] != self.tracker_id:
                    raise RuntimeError('native记录与当前tracker/图像时间戳不匹配')
                detail=record.pop('init_detail',None)
                now=time.monotonic_ns()
                if self.role=='travel' and detail is not None:
                    detail.update(frame_track_wall_ms=wall_ms,frame_track_cpu_ms=cpu_ms,
                                  registered_samples=self.registered_since_frame,
                                  registered_first_ns=self.registered_first_ns,registered_last_ns=self.registered_last_ns,
                                  registration_total=self.registration_total)
                    summary=self.init_reporter.process(record,detail,self.session.emit,now)
                    if summary:print(summary,flush=True)
                self.registered_since_frame=0;self.registered_first_ns=self.registered_last_ns=None
                if self.role=='travel' and feedback:
                    feedback.frame(record)
                    mode=record.get('guard_mode')
                    if mode==2 and now-self.last_imu_report_ns>=5_000_000_000:
                        self.last_imu_report_ns=now
                        print(f"[纯IMU] 持续={record['guard_propagation_s']:.2f}s "
                              f"速度={record['guard_imu_speed']:.3f}m/s 角速度={record['guard_imu_omega']:.3f}rad/s "
                              f"连续超限={record['guard_imu_exceed_s']:.2f}s",flush=True)
                    if mode is not None and mode!=self.session.last_guard_mode:
                        self.session.last_guard_mode=mode
                        self.session.emit('nav_guard_transition',tracker_id=self.tracker_id,
                            timestamp_ns=int(timestamp),mode=mode,reason=record.get('guard_reason'),
                            source=record.get('guard_source'))
                        print('[定位保护] '+{0:'视觉准备',1:'视觉＋IMU',2:'IMU接管',3:'需要停车准备IMU'}.get(mode,str(mode))+
                              '；原因='+str(record.get('guard_reason'))+
                              {7:'（纯IMU速度持续超限）',8:'（纯IMU角速度持续超限）',9:'（IMU数据或传播结果无效）'}.get(record.get('guard_reason'),''),flush=True)
                self.session.by_timestamp[int(timestamp)] = self.tracker_id
                if len(self.session.by_timestamp) > 4096:
                    self.session.by_timestamp.pop(next(iter(self.session.by_timestamp)))
                self.session.emit('frame', role=self.role, track_wall_ms=wall_ms, track_cpu_ms=cpu_ms,
                    diagnostic_capture_ms=(time.monotonic_ns()-snapshot_started)/1e6, **record)
            except Exception as exc:
                self.session.emit('diagnostic_error', tracker_id=self.tracker_id,
                                  timestamp_ns=int(timestamp), error=repr(exc))
            return result
        finally:
            self.session.native.context(-1)
