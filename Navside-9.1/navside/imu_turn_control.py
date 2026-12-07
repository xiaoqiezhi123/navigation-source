"""Exclusive velocity ownership and cuVSLAM initialization turn worker.

No camera, inference, pose-receiver socket or navigation process is opened here.
The shared file lock serializes revocation with each velocity send.
"""
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import socket
import struct
import sys
import threading
import time


def validate_settings(settings):
    if not isinstance(settings, dict) or type(settings.get('enabled', False)) is not bool:
        raise ValueError('imu_init_turn.enabled 必须为 true/false')
    result = dict(enabled=settings.get('enabled', False), yaw_rate=settings.get('yaw_rate', .6),
                  mode=settings.get('mode','time'),
                  left_s=settings.get('left_s',2.),
                  left_step_s=settings.get('left_step_s',0.),
                  left_yaw_rate=settings.get('left_yaw_rate',settings.get('yaw_rate',.6)),
                  right_yaw_rate=settings.get('right_yaw_rate',settings.get('yaw_rate',.6)),
                  right_start_s=settings.get('right_start_s', 3.),
                  right_step_s=settings.get('right_step_s', .5), max_rounds=settings.get('max_rounds', 5),
                  angle_start_deg=settings.get('angle_start_deg',30.),angle_step_deg=settings.get('angle_step_deg',10.),
                  angle_tolerance_deg=settings.get('angle_tolerance_deg',5.),stop_s=settings.get('stop_s',2.))
    if result['mode'] not in ('time','angle','time_return'):
        raise ValueError('imu_init_turn.mode 必须为time、angle或time_return')
    for name in ('yaw_rate', 'left_yaw_rate', 'right_yaw_rate', 'left_s', 'right_start_s', 'right_step_s'):
        v = result[name]
        if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0:
            raise ValueError('imu_init_turn.'+name+' 必须为有效正数')
    increment=result['left_step_s']
    if isinstance(increment,bool) or not isinstance(increment,(int,float)) or not math.isfinite(increment) or increment<0:
        raise ValueError('imu_init_turn.left_step_s 必须为有效非负数')
    if any(result[k] > .6 for k in ('yaw_rate','left_yaw_rate','right_yaw_rate')):
        raise ValueError('初始化目标角速度不得超过0.6 rad/s')
    if type(result['max_rounds']) is not int or not 1 <= result['max_rounds'] <= 5:
        raise ValueError('初始化最多允许1～5轮')
    for name in ('angle_start_deg','angle_step_deg','angle_tolerance_deg','stop_s'):
        if isinstance(result[name],bool) or not isinstance(result[name],(int,float)) or not math.isfinite(result[name]) or result[name]<=0:
            raise ValueError('imu_init_turn.'+name+' 必须为有效正数')
    if result['angle_tolerance_deg']>=result['angle_start_deg'] or result['angle_start_deg']+(result['max_rounds']-1)*result['angle_step_deg']>=90:
        raise ValueError('转向容差须小于初始角度，最大左右目标角须小于90度')
    return result


def stable_imu(snapshot):
    fast=snapshot.get('fast',{})
    now=time.monotonic_ns()
    return bool(not snapshot.get('error') and fast.get('imu_stable') and fast.get('imu_ready')
        and fast.get('mode')==1 and fast.get('tracker_id')==snapshot.get('tracker')
        and now-fast.get('frame_monotonic_ns',0)<=500_000_000
        and now-fast.get('imu_monotonic_ns',0)<=200_000_000)


def initialized_imu(snapshot):
    fast=snapshot.get('fast',{})
    return bool(not snapshot.get('error') and fast.get('native_initialized')
                and fast.get('tracker_id')==snapshot.get('tracker'))


def current_guard_usable(snapshot,now_ns=None):
    now=time.monotonic_ns() if now_ns is None else now_ns
    fast=snapshot.get('fast',{});frame=snapshot.get('frame')
    return bool(not snapshot.get('error') and snapshot.get('tracker') is not None
        and fast.get('tracker_id')==snapshot['tracker'] and frame
        and frame.get('tracker_id')==snapshot['tracker'] and frame.get('success')==1
        and fast.get('imu_ready') and fast.get('mode') in (1,2)
        and 0<=now-fast.get('frame_monotonic_ns',0)<=500_000_000
        and 0<=now-fast.get('imu_monotonic_ns',0)<=200_000_000)


class RecoveryGate:
    """One recovery per sustained outage, rearmed after ten stable seconds."""
    def __init__(self):
        self.key=None;self.bad_since=None;self.healthy_since=None;self.attempted=False

    def observe(self,key,usable,stable,now,confirmed_fault=False):
        if key!=self.key:
            self.key=key;self.bad_since=self.healthy_since=None;self.attempted=False
        if usable:
            self.bad_since=None
            if stable:
                if self.healthy_since is None:self.healthy_since=now
                if now-self.healthy_since>=10.:self.attempted=False
            else:self.healthy_since=None
            return 'ready' if stable else 'verifying'
        self.healthy_since=None
        if self.bad_since is None:self.bad_since=now
        if not confirmed_fault and now-self.bad_since<.5:return 'waiting'
        if self.attempted:return 'blocked'
        self.attempted=True
        return 'recover'


def validate_guard_settings(settings):
    if not isinstance(settings,dict) or type(settings.get('enabled',False)) is not bool:
        raise ValueError('visual_guard.enabled 必须为true/false')
    result=dict(enabled=settings.get('enabled',False))
    for key,default in [('entry_speed_m_s',2.),('entry_omega_rad_s',2.5),('recovery_speed_m_s',1.5),
                        ('recovery_omega_rad_s',2.),('imu_max_speed_m_s',2.5),
                        ('imu_max_omega_rad_s',2.5),('imu_exceed_duration_s',.2)]:
        value=settings.get(key,default)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise ValueError('visual_guard.'+key+' 必须为有效正数')
        result[key]=float(value)
    value=settings.get('max_propagation_s',2.)
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
        raise ValueError('visual_guard.max_propagation_s 必须为有效非负数，0表示不限时')
    result['max_propagation_s']=float(value)
    count=settings.get('recovery_frames',30)
    if type(count) is not int or not 1<=count<=120:
        raise ValueError('visual_guard.recovery_frames 必须为1～120整数')
    result['recovery_frames']=count
    if result['recovery_speed_m_s']>=result['entry_speed_m_s'] or result['recovery_omega_rad_s']>=result['entry_omega_rad_s']:
        raise ValueError('恢复阈值须小于进入阈值')
    return result


class ControlLease:
    TTL_NS = 2_000_000_000

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory/'owner.json'
        self.lockpath = self.directory/'owner.lock'

    @contextmanager
    def locked(self):
        with self.lockpath.open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                data = json.loads(self.path.read_text()) if self.path.exists() else {}
                yield data
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def write(self, data):
        # Caller holds owner.lock; replacement also survives a killed writer.
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(data, separators=(',', ':')))
        temporary.replace(self.path)

    def grant(self, token, session, remote):
        with self.locked() as data:
            if data.get('token'):
                raise RuntimeError('底盘初始化发送权尚未释放')
            now = time.monotonic_ns()
            self.write(dict(token=token, session_id=session, remote=remote, client_ns=now, server_ns=now))

    def revoke(self, token=None, stop_sender=None):
        with self.locked() as data:
            if token is None or data.get('token') == token:
                old = dict(data)
                try:
                    if data.get('token') and stop_sender is not None:
                        stop_sender()
                finally:
                    self.write({})
                return old
        return {}

    def server_tick(self, token):
        with self.locked() as data:
            now = time.monotonic_ns()
            if data.get('token') != token or now-data['client_ns'] > self.TTL_NS:
                self.write({})
                return False
            if now-data['server_ns'] >= 200_000_000:
                data['server_ns'] = now
                self.write(data)
            return True

    def transmit(self, token, sender, target):
        with self.locked() as data:
            now = time.monotonic_ns()
            if (data.get('token') != token or now-data.get('client_ns', 0) > self.TTL_NS
                    or (data.get('remote') and now-data.get('server_ns', 0) > self.TTL_NS)):
                raise RuntimeError('初始化底盘发送权已失效')
            sent = sender.send(target)
            zero=target==0
            changed=data.get('zero_command')!=zero
            if changed:
                data['zero_command']=zero
                data['zero_since_ns']=now if zero else 0
            if changed or now-data['client_ns'] >= 200_000_000:
                data['client_ns'] = now
                self.write(data)
            return sent

    def stop_owner(self, token, sender):
        with self.locked() as data:
            if data.get('token') == token:
                sender.send(0.)


class YawSender:
    """Same 3-float UDP packet; angle mode sends its fixed command directly."""
    def __init__(self, deploy_path, slew_override=None, fixed_rate=False):
        import yaml
        cfg = yaml.safe_load(Path(deploy_path).read_text())
        self.address = (cfg.get('cmd_remote_ip', '127.0.0.1'), int(cfg.get('cmd_remote_port', 8080)))
        self.slew = float(slew_override if slew_override is not None else cfg.get('cmd_slew_wz', 4.))
        if not math.isfinite(self.slew) or self.slew <= 0:
            raise ValueError('底盘转向斜坡必须为有效正数')
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.fixed_rate = fixed_rate
        self.previous, self.previous_time = 0., time.monotonic()

    def send(self, target):
        now = time.monotonic()
        if target == 0:
            value = 0.
        elif self.fixed_rate:
            value = target
        else:
            step = self.slew*max(0., now-self.previous_time)
            value = self.previous+max(-step, min(step, target-self.previous))
        self.socket.sendto(struct.pack('3f', 0., 0., value), self.address)
        self.previous, self.previous_time = value, now
        return value

    def close(self):
        self.socket.close()


class TurnWorker(threading.Thread):
    def __init__(self, directory, process, lease, token, settings, deploy_path, slew, results,
                 static_only=False, bootstrap_enabled=True):
        super().__init__(daemon=True, name='imu-init-turn')
        # Import the scalar watcher without importing navside's policy adapter.
        script_dir = str(Path(__file__).resolve().parents[1]/'scripts')
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from imu_init_turn import Watcher
        self.watcher = Watcher(Path(directory), process.pid)
        self.directory, self.process, self.lease, self.token = Path(directory), process, lease, token
        self.settings, self.deploy_path, self.slew, self.results = settings, deploy_path, slew, results
        self.cancelled = threading.Event()
        self.sender = None
        self.tracker = self.anchor = None
        self.minimum_ns = time.monotonic_ns()
        self.static_only = static_only
        self.bootstrap_enabled = bootstrap_enabled

    def cancel_and_stop(self):
        self.cancelled.set()
        try:
            with self.lease.locked() as data:
                if data.get('token') == self.token:
                    try:
                        if self.sender is not None:
                            self.sender.send(0.)
                    finally:
                        self.lease.write({})
        finally:
            self.watcher.done.set()
            if self.is_alive():
                self.join(timeout=3)
            if self.watcher.is_alive():
                self.watcher.join(timeout=2)

    def _finish_sender(self, sender):
        # Use the same lock as cancellation/transmit: never leave a closed
        # sender reachable by cancel_and_stop, including after worker failure.
        with self.lease.locked() as data:
            if self.sender is not sender:
                return
            try:
                if data.get('token') == self.token:
                    sender.send(0.)
            finally:
                if self.sender is sender:
                    self.sender = None
                sender.close()

    def log(self, stream, kind, **fields):
        row = dict(kind=kind, token=self.token, monotonic_ns=time.monotonic_ns(), wall_time_ns=time.time_ns())
        row.update(fields)
        stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        stream.flush()

    def tick(self, sender, target, stream, phase, round_id, ready=True, snapshot=None):
        if self.cancelled.is_set():
            raise RuntimeError('初始化转向已取消')
        if self.process.poll() is not None:
            raise RuntimeError('cuVSLAM进程已退出')
        s = self.watcher.snapshot() if snapshot is None else snapshot
        if s['error']:
            raise RuntimeError('诊断读取失败：'+s['error'])
        f, p, a = s['frame'], s['pose'], s['anchor']
        now = time.monotonic_ns()
        if ready:
            if s['tracker'] != self.tracker or not a or a['generation'] != self.anchor:
                raise RuntimeError('初始化期间行进tracker或锚点改变')
            fast=s.get('fast',{})
            if self.settings['mode'] in ('angle','time_return') or self.static_only:
                if (fast.get('tracker_id')!=self.tracker or fast.get('anchor_generation')!=self.anchor
                        or (self.settings['mode']!='time_return' and now-fast.get('imu_monotonic_ns',0)>200_000_000)
                        or (fast.get('angle_error') and not self.static_only
                            and (self.settings['mode']=='angle' or phase.startswith('angle')))):
                    raise RuntimeError('初始化角度反馈失效或IMU中断')
            elif (not f or not p or f['success'] != 1 or now-f['monotonic_ns'] > 2_000_000_000
                    or now-p['monotonic_ns'] > 2_000_000_000):
                raise RuntimeError('初始化期间有效位姿/跟踪帧中断')
        sent = self.lease.transmit(self.token, sender, target)
        # 50Hz compact command evidence, rather than another tracker/solver.
        stream.write(json.dumps(dict(kind='turn_command', token=self.token, monotonic_ns=now,
                                     round=round_id, phase=phase, target_wz=target, sent_wz=sent,
                                     angle_deg=s.get('fast',{}).get('angle_deg')))+'\n')
        return s

    @staticmethod
    def angle_error(target, actual):
        return math.degrees(math.atan2(math.sin(math.radians(target-actual)),math.cos(math.radians(target-actual))))

    def turn_to(self, sender, stream, target, round_id, direction=None, timeout_s=None):
        # Sequence is left(+angle), right(-angle), left-return(0). Latch the
        # intended direction, so an overshoot can never reverse this leg.
        direction = (1. if target >= 0 else -1.) if direction is None else math.copysign(1.,direction)
        self.results.put(dict(token=self.token,progress=True,round=round_id,phase='angle',target_deg=target))
        self.log(stream,'turn_target',round=round_id,target_deg=target,
                 fixed_wz=direction*self.settings['yaw_rate'])
        deadline=time.monotonic()+(timeout_s if timeout_s is not None else
            max(8.,4*abs(target)/math.degrees(self.settings['yaw_rate'])+5.))
        actual=None
        previous_angle=None
        remaining=None
        while time.monotonic()<deadline:
            s=self.watcher.snapshot();fast=s.get('fast',{})
            actual=fast.get('angle_deg')
            if actual is None or not math.isfinite(actual):
                raise RuntimeError('没有有效实测转角')
            if previous_angle is None:
                remaining=self.angle_error(target,actual)
            else:
                # Keep progress continuous across +/-180 degrees. A wrapped
                # heading sign change far from zero is not a target crossing.
                remaining-=self.angle_error(actual,previous_angle)
            previous_angle=actual
            error=remaining
            if abs(error)<=self.settings['angle_tolerance_deg'] or direction*error<0:
                stop_reason='within_tolerance' if abs(error)<=self.settings['angle_tolerance_deg'] else 'passed_target'
                self.tick(sender,0.,stream,'angle_stop',round_id,snapshot=s)
                # Once stopped, only send zero during settling. Do not restart
                # or chase back if coasting/noise carries feedback out of range.
                self.hold(sender,stream,.15,round_id)
                # Confirm against a fused pose published after the chassis settled.
                if self.settings['mode']=='time_return':
                    settled=time.monotonic_ns()
                    confirm_deadline=time.monotonic()+1.
                    while time.monotonic()<confirm_deadline:
                        confirmed=self.tick(sender,0.,stream,'return_confirm',round_id)
                        if confirmed.get('fast',{}).get('angle_pose_monotonic_ns',0)>settled:
                            break
                        self.cancelled.wait(.02)
                    else:
                        self.log(stream,'return_confirmation',status='no_new_fused_pose')
                final=self.watcher.snapshot().get('fast',{}).get('angle_deg')
                if final is None or not math.isfinite(final):
                    raise RuntimeError('停车后没有有效实测转角')
                final_error=self.angle_error(target,final)
                if abs(final_error)>self.settings['angle_tolerance_deg'] and direction*final_error<0:
                    stop_reason='passed_target'
                self.log(stream,'angle_stopped',round=round_id,target_deg=target,actual_deg=final,
                         error_deg=final_error,stop_reason=stop_reason,
                         in_tolerance=abs(final_error)<=self.settings['angle_tolerance_deg'])
                return final_error
            self.tick(sender,direction*self.settings['yaw_rate'],stream,'angle',round_id,snapshot=s)
            self.cancelled.wait(.02)
        raise RuntimeError(f'转角未在限时内到位：目标{target:+.1f}°，反馈{actual}°，固定角速度{self.settings["yaw_rate"]:.2f}rad/s')

    def hold(self,sender,stream,seconds,round_id):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            self.tick(sender,0.,stream,'stop',round_id)
            self.cancelled.wait(.02)

    def static_bootstrap(self,sender,stream,result):
        self.results.put(dict(token=self.token,bootstrap_request=True))
        self.log(stream,'static_bootstrap_requested')
        deadline=time.monotonic()+9
        while time.monotonic()<deadline:
            s=self.tick(sender,0.,stream,'static_bootstrap',result.get('round',0))
            fast=s.get('fast',{})
            if fast.get('bootstrap_token')==self.token:
                if fast.get('bootstrap_status')=='success' and stable_imu(s):
                    result.update(success=True,source=fast.get('source'),reason='静态/历史备用状态已连续稳定确认')
                    return
                if fast.get('bootstrap_status')=='failed':
                    raise RuntimeError(fast.get('bootstrap_error','静态与历史初始化失败'))
            self.cancelled.wait(.02)
        raise RuntimeError('原生静态初始化反馈超时')

    def return_to_anchor(self,sender,stream,round_id):
        deadline=time.monotonic()+3.
        while time.monotonic()<deadline:
            s=self.tick(sender,0.,stream,'return_wait',round_id)
            fast=s.get('fast',{})
            if not fast.get('angle_error') and fast.get('angle_deg') is not None:break
            self.cancelled.wait(.02)
        else:raise RuntimeError('IMU已可用，但回正角度尚不可信，保持停车')
        error=self.angle_error(0.,fast['angle_deg'])
        timeout=max(8.,4*abs(math.radians(error))/self.settings['yaw_rate']+3.)
        final_error=self.turn_to(sender,stream,0.,round_id,direction=error,timeout_s=timeout)
        if abs(final_error)>self.settings['angle_tolerance_deg']:
            self.log(stream,'return_tolerance_warning',error_deg=final_error,
                     tolerance_deg=self.settings['angle_tolerance_deg'],action='continue_without_reverse')
            self.results.put(dict(token=self.token,progress=True,return_warning=True,error_deg=final_error))

    def timed_rounds(self,sender,stream,result):
        result['success']=False
        for round_id in range(1,self.settings['max_rounds']+1):
            right=self.settings['right_start_s']+(round_id-1)*self.settings['right_step_s']
            left=round(self.settings['left_s']+(round_id-1)*self.settings['left_step_s'],9)
            right=round(right,9)
            for phase,direction,seconds in [('left',1,left),('stop',0,self.settings['stop_s']),('right',-1,right),('stop',0,self.settings['stop_s'])]:
                self.log(stream,'turn_stage',round=round_id,phase=phase,seconds=seconds)
                self.results.put(dict(token=self.token,progress=True,round=round_id,phase=phase,seconds=seconds))
                deadline=time.monotonic()+seconds
                while time.monotonic()<deadline:
                    s=self.watcher.snapshot()
                    if initialized_imu(s):
                        self.tick(sender,0.,stream,'init_complete',round_id,snapshot=s)
                        result.update(success=True,round=round_id,tracker_id=self.tracker,source=1,frame=s['frame'])
                        break
                    rate=self.settings['left_yaw_rate'] if direction>0 else self.settings['right_yaw_rate']
                    self.tick(sender,direction*rate,stream,phase,round_id,snapshot=s)
                    self.cancelled.wait(min(.02,max(0.,deadline-time.monotonic())))
                self.lease.transmit(self.token,sender,0.)
                if result['success']:break
            if result['success']:break
            s=self.round_frame(sender,stream,round_id,time.monotonic_ns())
            result.update(success=initialized_imu(s) or stable_imu(s),round=round_id,tracker_id=self.tracker,
                          source=s.get('fast',{}).get('source'),frame=s['frame'])
            self.log(stream,'round_result',**result)
            if result['success']:break
        if not result['success']:
            if not self.bootstrap_enabled:
                result['reason']='最多轮次内未进入稳定惯性PnP'
                return
            self.static_bootstrap(sender,stream,result)
        # Failed rounds never return to zero. Success returns once to the same
        # localization reference, even after multiple accumulated rotations.
        self.return_to_anchor(sender,stream,result['round'])
        if result.get('source')==1:
            result.update(success=True,reason='正常IMU初始化已完成，已回正，直接交接下一阶段')
            return
        deadline=time.monotonic()+3.
        while time.monotonic()<deadline:
            s=self.tick(sender,0.,stream,'final_stability',result['round'])
            if stable_imu(s):
                result.update(success=True,source=s['fast'].get('source'),reason='IMU连续稳定，已回正并停车')
                return
            self.cancelled.wait(.02)
        raise RuntimeError('回正后IMU数据尚未连续稳定，保持停车')

    def angle_rounds(self,sender,stream,result):
        from imu_init_turn import inertial_pnp
        for round_id in range(1,self.settings['max_rounds']+1):
            angle=self.settings['angle_start_deg']+(round_id-1)*self.settings['angle_step_deg']
            self.turn_to(sender,stream,+angle,round_id)
            self.hold(sender,stream,self.settings['stop_s'],round_id)
            self.turn_to(sender,stream,-angle,round_id)
            self.hold(sender,stream,self.settings['stop_s'],round_id)
            self.turn_to(sender,stream,0.,round_id)
            stopped=time.monotonic_ns()
            self.hold(sender,stream,.2,round_id)
            s=self.round_frame(sender,stream,round_id,stopped)
            fast=s.get('fast',{})
            result.update(success=inertial_pnp(s['frame']) and fast.get('imu_ready',False)
                          and fast.get('mode')==1,round=round_id,frame=s['frame'])
            self.log(stream,'round_result',**result)
            if result['success']:
                result['reason']='转向轮次已停车，当前tracker已进入惯性PnP'
                return
        if self.bootstrap_enabled:
            self.static_bootstrap(sender,stream,result)
        else:
            result.update(success=False,reason='最多转向轮次内未进入惯性PnP；原生备用初始化已关闭')

    def round_frame(self,sender,stream,round_id,stopped_ns):
        deadline=time.monotonic()+1.2
        while time.monotonic()<deadline:
            s=self.tick(sender,0.,stream,'checking',round_id)
            f=s['frame'];fast=s.get('fast',{})
            if (f and f['monotonic_ns']>=stopped_ns
                    and fast.get('frame_monotonic_ns',0)>=stopped_ns):
                return s
            self.cancelled.wait(.02)
        raise RuntimeError('回正停车后没有新鲜跟踪帧')

    def run(self):
        from imu_init_turn import inertial_pnp
        sender = None
        result = dict(token=self.token, success=False, tracker_id=None, reason='未开始')
        try:
            sender = YawSender(self.deploy_path, self.slew, fixed_rate=self.settings['mode'] in ('angle','time_return'))
            self.sender = sender
            self.watcher.start()
            with (self.directory/'imu_turn_events.jsonl').open('a', encoding='utf-8') as stream:
                deadline = time.monotonic()+15
                while time.monotonic() < deadline:
                    s = self.tick(sender, 0., stream, 'waiting_frame', 0, ready=False)
                    f, p, a = s['frame'], s['pose'], s['anchor']
                    fast=s.get('fast',{})
                    if ((self.settings['mode'] in ('angle','time_return') or self.static_only) and a
                            and fast.get('tracker_id')==s['tracker'] and fast.get('anchor_generation')==a['generation']
                            and time.monotonic_ns()-fast.get('imu_monotonic_ns',0)<200_000_000
                            and fast.get('monotonic_ns',0)>=self.minimum_ns):
                        self.tracker,self.anchor=s['tracker'],a['generation']
                        result['tracker_id']=self.tracker
                        break
                    if (f and p and a and f['success'] == 1 and f['pnp'] == 1
                            and f['monotonic_ns'] >= self.minimum_ns
                            and f['monotonic_ns'] > a['monotonic_ns']
                            and time.monotonic_ns()-p['monotonic_ns'] < 2_000_000_000):
                        self.tracker, self.anchor = s['tracker'], a['generation']
                        result['tracker_id'] = self.tracker
                        break
                    self.cancelled.wait(.02)
                else:
                    raise RuntimeError('恢复VIO后未收到本次锚定的新鲜行进帧')
                result['success'] = inertial_pnp(s['frame'])
                if self.static_only:
                    self.static_bootstrap(sender,stream,result)
                elif self.settings['mode']=='angle':
                    self.angle_rounds(sender,stream,result)
                elif self.settings['mode']=='time_return':
                    self.timed_rounds(sender,stream,result)
                for round_id in (range(1, self.settings['max_rounds']+1) if self.settings['mode']=='time' and not self.static_only else []):
                    if result['success']:
                        break
                    right = self.settings['right_start_s']+(round_id-1)*self.settings['right_step_s']
                    for phase, direction, seconds in (
                            ('left', 1, 2.), ('stop', 0, 2.), ('right', -1, right),
                            ('stop', 0, 2.), ('left', 1, 2.)):
                        self.log(stream, 'turn_stage', round=round_id, phase=phase, seconds=seconds)
                        self.results.put(dict(token=self.token, progress=True, round=round_id,
                                              phase=phase, seconds=seconds))
                        end = time.monotonic()+seconds
                        while time.monotonic() < end:
                            started = time.monotonic()
                            self.tick(sender, direction*self.settings['yaw_rate'], stream, phase, round_id)
                            self.cancelled.wait(min(max(0., .02-(time.monotonic()-started)),
                                                    max(0., end-time.monotonic())))
                        self.lease.transmit(self.token, sender, 0.)
                    stopped = time.monotonic_ns()
                    end = time.monotonic()+2
                    while time.monotonic() < end:
                        s = self.tick(sender, 0., stream, 'checking', round_id)
                        if s['frame']['monotonic_ns'] >= stopped:
                            break
                        self.cancelled.wait(.02)
                    else:
                        raise RuntimeError('轮末停车后未收到新帧')
                    result.update(success=inertial_pnp(s['frame']), round=round_id, frame=s['frame'])
                    self.log(stream, 'round_result', **result)
                result['reason'] = result.get('reason') if result.get('reason')!='未开始' else ('进入惯性PnP' if result['success'] else
                                    f"{self.settings['max_rounds']}轮内未进入惯性PnP")
        except Exception as exc:
            result.update(success=False, reason=str(exc))
        finally:
            if sender is not None:
                try:
                    self._finish_sender(sender)
                except Exception as exc:
                    result.update(success=False, reason='停车发送失败：'+str(exc))
            # Keep a successful monitor live until the scheduler retires this
            # tracker; s/d must not authorize navigation using old success.
            if not result['success']:
                self.watcher.done.set()
                if self.watcher.is_alive():
                    self.watcher.join(timeout=2)
            try:
                with (self.directory/'imu_turn_events.jsonl').open('a', encoding='utf-8') as stream:
                    self.log(stream, 'init_turn_finished', **result)
            except OSError as exc:
                result.update(success=False, reason='初始化结果日志写入失败：'+str(exc))
                self.watcher.done.set()
            self.results.put(result)
