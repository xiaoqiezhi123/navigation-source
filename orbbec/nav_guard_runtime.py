"""Scalar navigation feedback and stopped-only IMU bootstrap; no devices or motion I/O."""
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def unit(v):
    n = math.sqrt(dot(v, v))
    if not math.isfinite(n) or n < 1e-9:
        raise ValueError('无效方向向量')
    return [x/n for x in v]


def multiply(a, b):
    av, bv = a[:3], b[:3]
    c = cross(av, bv)
    return [a[3]*bv[i]+b[3]*av[i]+c[i] for i in range(3)]+[a[3]*b[3]-dot(av, bv)]


def conjugate(q):
    return [-q[0], -q[1], -q[2], q[3]]


def rotate(q, v):
    return multiply(multiply(q, [*v, 0.]), conjugate(q))[:3]


def heading(q, up, forward):
    f0 = unit([forward[i]-dot(forward, up)*up[i] for i in range(3)])
    f = rotate(q, forward)
    f = unit([f[i]-dot(f, up)*up[i] for i in range(3)])
    return math.atan2(dot(up, cross(f0, f)), dot(f0, f))


def wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
    tmp.replace(path)


class Feedback:
    """Latest-only 50 Hz feedback, independent of the buffered event log."""
    def __init__(self, directory, cache_root=None, sensor='unknown', clock=time.monotonic_ns,
                 authorize_bootstrap=None, async_publish=False):
        self.directory = Path(directory)
        self.clock = clock
        self.authorize_bootstrap = authorize_bootstrap
        self.lock = threading.RLock()
        self.samples = deque(maxlen=3000)
        self.gyro_times = deque(maxlen=3000)
        self.q = [0., 0., 0., 1.]
        self.up = [0., -1., 0.]
        self.forward = [0., 0., 1.]
        self.bias = [0., 0., 0.]
        self.previous_gyro_ns = None
        self.last_write = 0
        self.last_frame = None
        self.frames = {}
        self.angle_history = deque(maxlen=3000)
        self.gyro_history = deque(maxlen=600)
        self.stable_since = self.stable_last = None
        self.verifying_id = None
        self.frequency = 200.
        self.last_publish = None
        self.anchor_pose = None
        self.calibration = None
        self.sensor = sensor
        self.cache_root = Path(cache_root) if cache_root else None
        self.cache = None
        self.pending = None
        self.request = None
        self.request_started = None
        self.last_check = 0
        self.last_cache = 0
        self.last_bias_check = 0
        self.data = dict(schema=1, tracker_id=None, anchor_generation=None, angle_deg=0.,
                         angle_source='gyro', imu_ready=False, mode=0, source=0,
                         bootstrap_token=None, bootstrap_status='idle')
        self.data.update(imu_stable=False,stable_frames=0,stable_duration_s=0.)
        self.async_publish=async_publish
        self.publish_stop=threading.Event()
        self.pending_payload=None
        self.publish_error=None
        self.publisher=None
        if async_publish:
            self.publisher=threading.Thread(target=self._publish_loop,name='imu-fast-feedback',daemon=True)
            self.publisher.start()

    def set_tracker(self, tid, calibration, frequency=200.):
        with self.lock:
            self.calibration = calibration
            self.frequency=frequency
            key = hashlib.sha256(json.dumps(dict(sensor=self.sensor, calibration=calibration,
                                            reference_map=os.environ.get('CUVSLAM_REFERENCE_MAP','')),
                                            sort_keys=True).encode()).hexdigest()[:24]
            self.cache_path = self.cache_root/(key+'.json') if self.cache_root and self.sensor!='unknown' else None
            self.cache = None
            if self.cache_path and self.cache_path.is_file():
                try:
                    cache = json.loads(self.cache_path.read_text())
                    age = time.time_ns()-cache['saved_ns']
                    if cache['identity'] == key and 0 <= age <= 86_400_000_000_000:
                        if self.valid_parameters(cache):
                            self.cache = cache
                            self.bias = list(cache['gyro_bias'])
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            self.identity = key
            self.data.update(tracker_id=tid, imu_ready=False, mode=0, source=0)
            self.data.pop('angle_error',None)
            self.last_frame = self.last_publish = None
            self.frames.clear()
            self.pending = self.request = None
            self.verifying_id=None
            self.stable_since = self.stable_last = None
            self.data.update(imu_stable=False,stable_frames=0,stable_duration_s=0.)
            self.data.update(bootstrap_token=None, bootstrap_status='idle')

    @staticmethod
    def valid_parameters(value):
        for key, limit in [('gyro_bias', .5), ('acc_bias', 3.), ('gravity_map', 15.)]:
            v = value.get(key)
            if not isinstance(v, list) or len(v) != 3 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in v):
                return False
            if math.sqrt(dot(v, v)) > limit:
                return False
        return 8. < math.sqrt(dot(value['gravity_map'], value['gravity_map'])) < 12.

    def anchor(self, pose, generation):
        with self.lock:
            self.anchor_pose = pose
            self.q = [0., 0., 0., 1.]
            self.previous_gyro_ns = None
            self.angle_history.clear()
            self.gyro_history.clear()
            if self.samples:
                tail=[s for s in self.samples if s[0]>=self.samples[-1][0]-1_000_000_000]
                acc = [sum(s[1][i] for s in tail)/len(tail) for i in range(3)]
                self.up = unit(acc)
            if self.calibration:
                self.forward = rotate(conjugate(self.calibration['rotation_xyzw']), [0.,0.,1.])
            self.data.update(anchor_generation=generation, anchor_monotonic_ns=self.clock(), angle_deg=0., angle_source='gyro')
            self.data.pop('angle_error',None)
            self.publish(force=True)

    def acquired(self, timestamp_ns, gyro_timestamp_ns, acceleration, gyro):
        with self.lock:
            now = self.clock()
            if not all(math.isfinite(x) for x in [*acceleration,*gyro]):
                return
            self.samples.append((now, list(acceleration), list(gyro)))
            if not self.data['imu_ready'] and now-self.last_bias_check>100_000_000:
                self.last_bias_check=now
                zero=False
                try:
                    owner=json.loads((self.directory.parent/'turn_control/owner.json').read_text())
                    zero=bool(owner.get('token') and owner.get('zero_command') and
                              now-owner.get('zero_since_ns',now)>500_000_000 and
                              now-owner.get('client_ns',0)<2_000_000_000)
                except (OSError,ValueError):
                    pass
                window=[s for s in self.samples if s[0]>=now-700_000_000]
                if zero and len(window)>=80:
                    mean=[sum(s[2][i] for s in window)/len(window) for i in range(3)]
                    variance=sum(sum((s[2][i]-mean[i])**2 for i in range(3)) for s in window)/len(window)
                    if math.sqrt(dot(mean,mean))<.03 and variance<.0001:
                        self.bias=mean
            self.data['imu_monotonic_ns'] = now
            self.data['gyro_timestamp_ns'] = int(gyro_timestamp_ns)
            if self.previous_gyro_ns is not None:
                dt = (gyro_timestamp_ns-self.previous_gyro_ns)/1e9
                if 0 < dt <= .1:
                    w = [gyro[i]-self.bias[i] for i in range(3)]
                    magnitude = math.sqrt(dot(w,w))
                    a = magnitude*dt
                    dq = [x*math.sin(a/2)/magnitude for x in w]+[math.cos(a/2)] if magnitude>1e-12 else [0.,0.,0.,1.]
                    self.q = unit4(multiply(self.q,dq))
                    self.data['angle_deg'] = math.degrees(heading(self.q,self.up,self.forward))
                    self.data['angle_source'] = 'gyro'
                    self.angle_history.append([int(gyro_timestamp_ns),self.data['angle_deg']])
                elif dt < 0 or dt > .1:
                    self.data['angle_error'] = 'IMU角度时间戳中断'
            if self.previous_gyro_ns is None or gyro_timestamp_ns != self.previous_gyro_ns:
                self.gyro_history.append((int(gyro_timestamp_ns),list(gyro)))
                self.previous_gyro_ns = gyro_timestamp_ns
            self.check_bootstrap(now)
            self.publish()

    def frame(self, record):
        with self.lock:
            self.last_frame = record
            self.frames[record['timestamp_ns']] = record
            if len(self.frames)>128:
                self.frames.pop(next(iter(self.frames)))
            self.data.update(frame_monotonic_ns=self.clock(), tracker_id=record['tracker_id'],
                imu_ready=bool(record.get('guard_imu_ready', record['state_after']==2)),
                mode=int(record.get('guard_mode',1 if record['state_after']==2 else 0)),
                source=int(record.get('guard_source',1 if record['state_after']==2 else 0)),
                visual_speed=record.get('guard_visual_speed'),visual_omega=record.get('guard_visual_omega'),
                recovery_count=record.get('guard_recovery_count',0),guard_reason=record.get('guard_reason',0),
                imu_speed=record.get('guard_imu_speed'),imu_omega=record.get('guard_imu_omega'),
                imu_exceed_s=record.get('guard_imu_exceed_s'),propagation_s=record.get('guard_propagation_s'))
            if self.data['imu_ready']:
                self.bias = list(record['output_gyro_bias'])
            # Only consecutive real, successful inertial solves count as stable.
            # Loading bootstrap parameters or repeating an old feedback file does not.
            good=(self.data['imu_ready'] and self.data['mode']==1 and record.get('success')==1
                  and record.get('pnp')==1 and record.get('integrated')==0
                  and record.get('state_before')==2)
            if 'sample_count' in record:
                dt=(record['timestamp_ns']-record['previous_timestamp_ns'])*1e-9
                expected=self.frequency*dt
                good=good and 0<dt<.1 and expected>0 and (
                    max(0.,expected-record['sample_count']-min(2.,expected*.5))/expected<=.1)
            ts=record['timestamp_ns']
            if good and (self.stable_last is None or 0<ts-self.stable_last<=100_000_000):
                if self.stable_since is None:self.stable_since=ts
                self.data['stable_frames']+=1
                self.stable_last=ts
                duration=(ts-self.stable_since)*1e-9
            else:
                self.stable_since = self.stable_last = None
                self.data['stable_frames']=0
                duration=0.
            self.data.update(imu_stable=good and duration>=.5 and self.data['stable_frames']>=10,
                             stable_duration_s=duration,native_initialized=record.get('state_after')==2)
            if self.request and record.get('guard_bootstrap_token') == self.request['request_id']:
                if record.get('guard_imu_ready'):
                    self.verifying_id=self.request['request_id']
                    self.data['bootstrap_status'] = 'verifying'
                    self.request = None
            if (self.verifying_id is not None and self.data['imu_stable']
                    and record.get('guard_bootstrap_token')==self.verifying_id):
                self.data['bootstrap_status']='success'
                self.verifying_id=None
            self.publish()

    def published(self, pose, timestamp_ns=None):
        with self.lock:
            self.last_publish = pose
            frame=self.frames.get(timestamp_ns) if timestamp_ns is not None else self.last_frame
            if (frame and (self.data.get('imu_stable') or self.data.get('native_initialized'))
                    and frame.get('success')==1 and frame.get('pnp')==1
                    and frame.get('integrated')==0 and frame.get('guard_mode',1)==1 and self.anchor_pose):
                self.rebase_angle(pose,timestamp_ns)
            elif self.anchor_pose and frame and frame.get('guard_mode',1)==1 and self.data['imu_ready'] and self.angle_history:
                rel = multiply(conjugate(self.anchor_pose['rotation_xyzw']),pose['rotation_xyzw'])
                up = rotate(conjugate(self.anchor_pose['rotation_xyzw']),[0.,-1.,0.])
                angle = heading(rel,up,[0.,0.,1.])
                # Correct slow gyro drift only with a visual candidate accepted by the native guard.
                measured=min(self.angle_history,key=lambda p:abs(p[0]-(timestamp_ns or p[0])))
                difference = wrap(angle-math.radians(measured[1])) if timestamp_ns is None or abs(measured[0]-timestamp_ns)<=50_000_000 else 0.
                correction = max(-math.radians(1.), min(math.radians(1.),difference))
                dq = [x*math.sin(correction/2) for x in self.up]+[math.cos(correction/2)]
                self.q = unit4(multiply(dq,self.q))
                for old in self.angle_history:
                    old[1]=math.degrees(wrap(math.radians(old[1])+correction))
                self.data['angle_deg'] = math.degrees(heading(self.q,self.up,self.forward))
                self.data['angle_source'] = 'gyro_corrected'
            if frame:
                self.save_cache(frame)
            self.publish()

    def request_bootstrap(self, token, source='auto'):
        with self.lock:
            if not token or len(token)>80 or source not in ('auto','static','cache'):
                raise ValueError('无效初始化请求')
            if self.authorize_bootstrap and not self.authorize_bootstrap(token):
                raise RuntimeError('初始化控制权未确认，拒绝清零速度')
            self.pending = dict(token=token,source=source,tracker_id=self.data['tracker_id'])
            self.request = None
            self.verifying_id=None
            self.request_started = self.clock()
            self.data.update(bootstrap_token=token,bootstrap_status='sampling',bootstrap_error=None)
            self.publish(force=True)

    def check_bootstrap(self, now):
        if not (self.pending or self.request) or now-self.last_check < 50_000_000:
            return
        self.last_check = now
        if not self.bootstrap_authorized() or not self.pending:
            return
        elapsed = (now-self.request_started)/1e9
        window = [s for s in self.samples if s[0]>=max(self.request_started,now-2_000_000_000)]
        stationary = False
        if len(window)>=300 and window[-1][0]-window[0][0]>=1_800_000_000:
            acc = [sum(s[1][i] for s in window)/len(window) for i in range(3)]
            gyro = [sum(s[2][i] for s in window)/len(window) for i in range(3)]
            avar = sum(sum((s[1][i]-acc[i])**2 for i in range(3)) for s in window)/len(window)
            gvar = sum(sum((s[2][i]-gyro[i])**2 for i in range(3)) for s in window)/len(window)
            stationary = avar<.04 and gvar<.0004 and math.sqrt(dot(gyro,gyro))<.08 and 8<math.sqrt(dot(acc,acc))<12
        if stationary and self.pending['source']!='cache':
            ba = list(self.cache['acc_bias']) if self.cache else [0.,0.,0.]
            gbody = [-x*9.81 for x in unit([acc[i]-ba[i] for i in range(3)])]
            self.make_request(gyro,ba,gbody,2)
        elif elapsed>=5 or self.pending['source']=='cache':
            if self.cache and self.anchor_pose and not self.data.get('angle_error'):
                # New travel-odometry axes coincide with the rig axes at localization.
                gbody = rotate(conjugate(self.anchor_pose['rotation_xyzw']),self.cache['gravity_map'])
                if self.calibration:
                    gbody = rotate(conjugate(self.calibration['rotation_xyzw']),gbody)
                # The stopped robot may have turned since localization. q maps
                # its current IMU axes to the IMU axes at that localization.
                gbody = rotate(conjugate(self.q),gbody)
                self.make_request(self.cache['gyro_bias'],self.cache['acc_bias'],gbody,3)
            else:
                self.data.update(bootstrap_status='failed',bootstrap_error='静态窗口不可信，且历史参数或当前朝向不可用')
                self.pending = None

    def make_request(self, bg, ba, gravity_body, source):
        self.request = dict(request_id=int(time.time_ns()%1_000_000_000_000),
            tracker_id=self.pending['tracker_id'],gyro_bias=list(bg),acc_bias=list(ba),
            gravity_body=list(gravity_body),source=source)
        self.data['bootstrap_status'] = 'submitted'
        self.pending = None

    def take_request(self, tid):
        with self.lock:
            if not self.bootstrap_authorized():
                return None
            return dict(self.request) if self.request and self.request['tracker_id']==tid else None

    def bootstrap_authorized(self):
        if not self.pending and not self.request and self.verifying_id is None:
            return True
        token=self.data.get('bootstrap_token')
        if self.authorize_bootstrap and token and not self.authorize_bootstrap(token):
            self.pending = self.request = None
            self.verifying_id=None
            self.data.update(bootstrap_status='failed',bootstrap_error='初始化零速控制权已撤销或超时')
            return False
        return True

    def save_cache(self, f):
        if not self.cache_path or not f or self.data['source']!=1 or self.data['mode']!=1 or not self.last_publish:
            return
        now = self.clock()
        if now-self.last_cache<5_000_000_000:
            return
        # World_from_rig at this native output, followed by the published map rotation.
        rim = f['output_rotation']
        from imu_height_report import rotation
        import numpy as np
        r_odom_rig = np.asarray(rim).reshape(3,3)@rotation(self.calibration['rotation_xyzw']).T
        r_map_odom = rotation(self.last_publish['rotation_xyzw'])@r_odom_rig.T
        candidate = dict(identity=self.identity,saved_ns=time.time_ns(),gyro_bias=f['output_gyro_bias'],
                         acc_bias=f['output_acc_bias'],gravity_map=(r_map_odom@np.asarray(f['gravity_after'])).tolist())
        if self.valid_parameters(candidate):
            atomic_json(self.cache_path,candidate)
            self.cache = candidate
            self.last_cache = now

    def publish(self, force=False):
        now = self.clock()
        if force or now-self.last_write>=20_000_000:
            self.data['monotonic_ns'] = now
            payload=dict(self.data)
            if self.async_publish:
                self.pending_payload=payload
            else:
                atomic_json(self.directory/'feedback.json',payload)
            self.last_write = now

    def _publish_loop(self):
        while True:
            with self.lock:
                payload,self.pending_payload=self.pending_payload,None
            if payload is not None:
                try:atomic_json(self.directory/'feedback.json',payload)
                except Exception as exc:self.publish_error=repr(exc)
            if self.publish_stop.is_set():
                with self.lock:
                    if self.pending_payload is None:return
            self.publish_stop.wait(.02)

    def close(self):
        if self.publisher:
            self.publish_stop.set()
            self.publisher.join(timeout=2)
            if self.publisher.is_alive():self.publish_error='反馈文件写入线程未退出'

    def rebase_angle(self, pose, timestamp_ns):
        # Recover a missed gyro interval from an accepted, timestamp-matched
        # fused orientation, then integrate only real gyro samples after it.
        if timestamp_ns is None or not self.calibration:return
        recent=[sample for sample in self.gyro_history if sample[0]>timestamp_ns]
        # A fused pose remains usable even without complete gyro coverage.
        # Missing intervals are not extrapolated from a single sample.
        rel=multiply(conjugate(self.anchor_pose['rotation_xyzw']),pose['rotation_xyzw'])
        extrinsic=self.calibration['rotation_xyzw']
        q=multiply(multiply(conjugate(extrinsic),rel),extrinsic)
        previous=timestamp_ns
        skipped_gaps=0
        skipped_ns=0
        for ts,gyro in recent:
            dt=(ts-previous)*1e-9
            if dt<=0:continue
            if dt>.1:
                skipped_gaps+=1
                skipped_ns+=ts-previous
                previous=ts
                continue
            w=[gyro[i]-self.bias[i] for i in range(3)];magnitude=math.sqrt(dot(w,w))
            dq=[x*math.sin(magnitude*dt/2)/magnitude for x in w]+[math.cos(magnitude*dt/2)] if magnitude>1e-12 else [0.,0.,0.,1.]
            q=unit4(multiply(q,dq));previous=ts
        self.q=unit4(q)
        self.angle_history.clear()
        self.data['angle_deg']=math.degrees(heading(self.q,self.up,self.forward))
        self.angle_history.append([previous,self.data['angle_deg']])
        self.data.pop('angle_error',None)
        self.data['angle_source']='pose_rebased_partial' if skipped_gaps or not recent else 'pose_rebased'
        self.data['angle_rebase_gap_count']=skipped_gaps
        self.data['angle_rebase_skipped_ms']=skipped_ns/1e6
        self.data['angle_rebase_gyro_samples']=len(recent)
        self.data['angle_pose_timestamp_ns']=timestamp_ns
        self.data['angle_pose_monotonic_ns']=self.clock()


def unit4(q):
    n = math.sqrt(dot(q,q))
    if not math.isfinite(n) or n<1e-12:
        raise ValueError('无效姿态四元数')
    return [v/n for v in q]
