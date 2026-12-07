"""No hardware: turn targets, cancellation, readiness and scheduler continuation."""
import argparse
import io
from pathlib import Path
import queue
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'navside'))
from imu_turn_control import TurnWorker,ControlLease,YawSender,RecoveryGate,validate_settings,validate_guard_settings
from task_nav_scheduler import (TaskNavScheduler,STATE_SEGMENT,STATE_AWAIT_GO,STATE_PAUSED,
    STATE_IMU_INITIALIZING,STATE_IMU_RELEASE,STATE_WAIT_PATH_READY,STATE_WAIT_PATH_RUNNING,STATE_PLANNING)


class TurnTests(unittest.TestCase):
    def settings(self):return validate_settings(dict(enabled=True,mode='angle',yaw_rate=.5))

    def test_target_schedule_is_relative_to_same_start_and_always_returns_zero(self):
        w=object.__new__(TurnWorker)
        w.settings=self.settings();w.token='test';w.bootstrap_enabled=True
        targets=[];holds=[];checks=[0]
        w.turn_to=lambda sender,stream,target,round_id:targets.append(target)
        w.hold=lambda sender,stream,seconds,round_id:holds.append(seconds)
        def snapshot():
            checks[0]+=1
            return dict(frame=dict(success=1,state_before=2 if checks[0]>=2 else 0,pnp=1,integrated=0),fast=dict(imu_ready=True,mode=1))
        w.watcher=SimpleNamespace(snapshot=snapshot)
        w.round_frame=lambda *a:snapshot()
        w.log=lambda *a,**k:None
        w.static_bootstrap=lambda *a:self.fail('两轮成功，不应进入静态备用')
        result=dict(success=False)
        w.angle_rounds(None,None,result)
        self.assertEqual(targets,[30,-30,0,40,-40,0])
        self.assertEqual(holds,[2,2,.2,2,2,.2])
        self.assertTrue(result['success'])

    def test_five_failed_rounds_end_in_static_backup(self):
        w=object.__new__(TurnWorker);w.settings=self.settings();w.token='test';w.bootstrap_enabled=True
        targets=[];fallback=[]
        w.turn_to=lambda s,st,t,r:targets.append(t)
        w.hold=lambda *a:None;w.log=lambda *a,**k:None
        w.watcher=SimpleNamespace(snapshot=lambda:dict(frame=dict(success=1,state_before=0,pnp=1,integrated=0)))
        w.round_frame=lambda *a:w.watcher.snapshot()
        w.static_bootstrap=lambda *a:fallback.append(True)
        w.angle_rounds(None,None,{})
        self.assertEqual(targets[-3:],[70,-70,0]);self.assertEqual(len(targets),15)
        self.assertEqual(fallback,[True])

    def test_disabled_native_guard_never_sends_a_bootstrap(self):
        w=object.__new__(TurnWorker);w.settings=self.settings();w.settings['max_rounds']=1
        w.token='test';w.bootstrap_enabled=False
        w.turn_to=lambda *a:None;w.hold=lambda *a:None;w.log=lambda *a,**k:None
        w.round_frame=lambda *a:dict(frame=dict(success=0,state_before=0,pnp=0,integrated=0))
        w.static_bootstrap=lambda *a:self.fail('关闭保护后不应调用原生备用初始化')
        result={};w.angle_rounds(None,None,result)
        self.assertFalse(result['success']);self.assertIn('已关闭',result['reason'])

    def test_angle_wrap_at_pi(self):
        self.assertAlmostEqual(TurnWorker.angle_error(-179,179),2)
        self.assertAlmostEqual(TurnWorker.angle_error(179,-179),-2)

    def test_imu_limit_settings_allow_zero_horizon_but_not_invalid_thresholds(self):
        v=validate_guard_settings(dict(enabled=True,max_propagation_s=0))
        self.assertEqual(v['max_propagation_s'],0)
        self.assertEqual(v['imu_max_speed_m_s'],2.5)
        self.assertEqual(v['imu_max_omega_rad_s'],2.5)
        self.assertEqual(v['imu_exceed_duration_s'],.2)
        for field in ('imu_max_speed_m_s','imu_max_omega_rad_s','imu_exceed_duration_s'):
            for value in (0,-1,True,float('nan'),float('inf')):
                with self.assertRaises(ValueError):validate_guard_settings({field:value})
        for value in (-1,True,float('nan')):
            with self.assertRaises(ValueError):validate_guard_settings({'max_propagation_s':value})

    def test_settings_reject_nan_invalid_tolerance_and_wrong_hysteresis(self):
        with self.assertRaises(ValueError):validate_settings(dict(mode='angle',angle_tolerance_deg=30))
        with self.assertRaises(ValueError):validate_settings(dict(yaw_rate=float('nan')))
        with self.assertRaises(ValueError):validate_guard_settings(dict(enabled=True,recovery_speed_m_s=3))

    def test_cancel_revokes_velocity_lease_and_sends_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            lease=ControlLease(directory);lease.grant('test','session',False)
            worker=TurnWorker(directory,SimpleNamespace(pid=123,poll=lambda:None),lease,'test',self.settings(),Path('unused'),None,queue.Queue())
            sent=[];worker.sender=SimpleNamespace(send=sent.append)
            worker.cancel_and_stop()
            self.assertEqual(sent,[0.])
            with lease.locked() as record:self.assertEqual(record,{})

    def test_stopped_static_recovery_accepts_new_imu_after_an_old_heading_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            lease=ControlLease(directory);lease.grant('test','session',False)
            worker=TurnWorker(directory,SimpleNamespace(pid=123,poll=lambda:None),lease,'test',
                self.settings(),Path('unused'),None,queue.Queue(),static_only=True)
            worker.tracker=3;worker.anchor=1
            worker.watcher=SimpleNamespace(snapshot=lambda:dict(error=None,tracker=3,frame=None,pose=None,
                anchor=dict(generation=1),fast=dict(tracker_id=3,anchor_generation=1,
                    imu_monotonic_ns=time.monotonic_ns(),angle_error='旧时间戳中断')))
            sent=[]
            worker.tick(SimpleNamespace(send=lambda value:sent.append(value) or value),0.,io.StringIO(),'static',0)
            self.assertEqual(sent,[0.])


class FixedTurnTests(unittest.TestCase):
    def leg(self,angles,target,direction=None):
        worker=object.__new__(TurnWorker)
        worker.settings=validate_settings(dict(enabled=True,mode='angle',yaw_rate=.5))
        worker.token='test';worker.results=queue.Queue()
        clock=[0.];current=[angles[0]];remaining=iter(angles)
        def snapshot():
            current[0]=next(remaining,current[0])
            return dict(fast=dict(angle_deg=current[0]))
        worker.watcher=SimpleNamespace(snapshot=snapshot)
        worker.cancelled=SimpleNamespace(wait=lambda seconds:clock.__setitem__(0,clock[0]+seconds))
        sent=[];events=[]
        worker.tick=lambda sender,wz,*args,**kwargs:sent.append(wz)
        worker.hold=lambda sender,stream,seconds,round_id:sent.append(0.)
        worker.log=lambda stream,kind,**fields:events.append(dict(kind=kind,**fields))
        with patch('imu_turn_control.time.monotonic',side_effect=lambda:clock[0]):
            worker.turn_to(None,None,target,1,direction=direction)
        return sent,events[-1]

    def test_fixed_left_rate_does_not_taper_and_stop_stays_latched(self):
        sent,stop=self.leg([0,12,24,25,23],30)
        self.assertEqual(sent,[.5,.5,.5,0.,0.])
        self.assertEqual(stop['actual_deg'],23)
        self.assertFalse(stop['in_tolerance'])

    def test_left_overshoot_beyond_tolerance_stops_without_reversing(self):
        sent,stop=self.leg([0,22,38,41],30)
        self.assertEqual(sent,[.5,.5,0.,0.])
        self.assertEqual(stop['stop_reason'],'passed_target')
        self.assertFalse(stop['in_tolerance'])

    def test_right_overshoot_beyond_tolerance_stops_without_reversing(self):
        sent,stop=self.leg([30,2,-22,-38,-40],-30)
        self.assertEqual(sent,[-.5,-.5,-.5,0.,0.])
        self.assertEqual(stop['stop_reason'],'passed_target')

    def test_return_to_zero_overshoot_stops_without_turning_right(self):
        sent,stop=self.leg([-30,-10,9,11],0)
        self.assertEqual(sent,[.5,.5,0.,0.])
        self.assertEqual(stop['stop_reason'],'passed_target')

    def test_starting_past_target_never_chases_back(self):
        sent,stop=self.leg([37,39],30)
        self.assertEqual(sent,[0.,0.])
        self.assertEqual(stop['stop_reason'],'passed_target')

    def test_heading_wrap_near_opposite_direction_is_not_false_arrival(self):
        sent,stop=self.leg([179,-179,170,20,4,3],0,direction=-1)
        self.assertEqual(sent,[-.5,-.5,-.5,-.5,0.,0.])
        self.assertTrue(stop['in_tolerance'])

    def test_fixed_sender_puts_exact_rate_and_zero_in_packets(self):
        packets=[]
        with tempfile.TemporaryDirectory() as directory:
            cfg=Path(directory)/'deploy.yaml';cfg.write_text('cmd_slew_wz: 4\n')
            sock=SimpleNamespace(sendto=lambda packet,address:packets.append(struct.unpack('3f',packet)),close=lambda:None)
            with patch('imu_turn_control.socket.socket',return_value=sock):
                sender=YawSender(cfg,fixed_rate=True)
            for rate in [.5,.5,0.,-.5,0.]:
                self.assertEqual(sender.send(rate),rate)
            sender.close()
        self.assertEqual(packets,[(0.,0.,rate) for rate in [.5,.5,0.,-.5,0.]])

    def test_legacy_sender_keeps_its_slew_behavior(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg=Path(directory)/'deploy.yaml';cfg.write_text('cmd_slew_wz: 4\n')
            sock=SimpleNamespace(sendto=lambda *a:None,close=lambda:None)
            with patch('imu_turn_control.socket.socket',return_value=sock), \
                 patch('imu_turn_control.time.monotonic',side_effect=[0.,.01,.02]):
                sender=YawSender(cfg)
                self.assertAlmostEqual(sender.send(.5),.04)
                self.assertEqual(sender.send(0.),0.)
            sender.close()

    def test_real_worker_timeout_then_repeated_cancel_never_uses_closed_sender(self):
        clock=[10.]
        sent=[];closed=[]
        def send(rate):
            if closed:raise OSError(9,'Bad file descriptor')
            sent.append(rate)
            return rate
        sender=SimpleNamespace(send=send,close=lambda:closed.append(True))
        with tempfile.TemporaryDirectory() as directory, \
             patch('imu_turn_control.time.monotonic',side_effect=lambda:clock[0]), \
             patch('imu_turn_control.time.monotonic_ns',side_effect=lambda:int(clock[0]*1e9)), \
             patch('imu_turn_control.YawSender',return_value=sender) as ctor:
            lease=ControlLease(directory);lease.grant('test','session',False)
            worker=TurnWorker(directory,SimpleNamespace(pid=123,poll=lambda:None),lease,'test',
                validate_settings(dict(enabled=True,mode='angle',yaw_rate=.5)),Path('unused'),None,queue.Queue())
            worker.cancelled=SimpleNamespace(is_set=lambda:False,set=lambda:None,
                wait=lambda seconds:clock.__setitem__(0,clock[0]+seconds))
            def snapshot():
                now=int(clock[0]*1e9)
                return dict(error=None,tracker=3,anchor=dict(generation=1),pose=None,
                    frame=dict(success=1,state_before=0,pnp=1,integrated=0),
                    fast=dict(tracker_id=3,anchor_generation=1,monotonic_ns=now,
                              imu_monotonic_ns=now,angle_deg=17.))
            worker.watcher=SimpleNamespace(snapshot=snapshot,start=lambda:None,
                done=threading.Event(),is_alive=lambda:False)
            worker.run()
            ctor.assert_called_once_with(Path('unused'),None,fixed_rate=True)
            self.assertIsNone(worker.sender)
            self.assertEqual(len(closed),1)
            self.assertEqual(sent[-1],0.)
            self.assertTrue(all(rate in (0.,.5) for rate in sent))
            results=[]
            while not worker.results.empty():results.append(worker.results.get_nowait())
            self.assertFalse(results[-1]['success'])
            self.assertIn('反馈17.0',results[-1]['reason'])
            worker.cancel_and_stop();worker.cancel_and_stop()
            worker._finish_sender(sender)
            self.assertEqual(len(closed),1)
            with lease.locked() as record:self.assertEqual(record,{})

    def test_finish_and_cancel_share_lock_and_clear_sender_before_close(self):
        with tempfile.TemporaryDirectory() as directory:
            lease=ControlLease(directory);lease.grant('test','session',False)
            worker=TurnWorker(directory,SimpleNamespace(pid=123,poll=lambda:None),lease,'test',
                validate_settings(dict(enabled=True,mode='angle',yaw_rate=.5)),Path('unused'),None,queue.Queue())
            started=threading.Event();release=threading.Event();closed=[];errors=[]
            def send(rate):
                if closed:raise OSError(9,'Bad file descriptor')
                started.set()
                if not release.wait(2):raise RuntimeError('test release timed out')
            sender=SimpleNamespace(send=send,close=lambda:closed.append(True));worker.sender=sender
            def finish():
                try:worker._finish_sender(sender)
                except Exception as exc:errors.append(exc)
            def cancel():
                try:worker.cancel_and_stop()
                except Exception as exc:errors.append(exc)
            first=threading.Thread(target=finish,daemon=True);first.start()
            self.assertTrue(started.wait(1))
            second=threading.Thread(target=cancel,daemon=True);second.start()
            release.set();first.join(2);second.join(2)
            self.assertFalse(first.is_alive());self.assertFalse(second.is_alive())
            self.assertEqual(errors,[]);self.assertEqual(closed,[True]);self.assertIsNone(worker.sender)
            with lease.locked() as record:self.assertEqual(record,{})

class SchedulerTests(unittest.TestCase):
    def scheduler(self):
        s=TaskNavScheduler(dict(sru=dict(enabled=True),imu_init_turn=dict(enabled=True,mode='angle'),
                          visual_guard=dict(enabled=True)),argparse.Namespace())
        now=time.monotonic_ns()
        snapshot=dict(tracker=3,frame=dict(tracker_id=3,success=1,state_before=2,pnp=1,integrated=0),error=None,
            fast=dict(tracker_id=3,imu_ready=True,imu_stable=True,mode=1,frame_monotonic_ns=now,imu_monotonic_ns=now))
        s._imu_worker=SimpleNamespace(watcher=SimpleNamespace(snapshot=lambda:snapshot))
        s._imu_ready=(0,0,3)
        s.log=lambda *a:None
        return s,snapshot

    def test_fresh_stable_imu_is_ready(self):
        s,_=self.scheduler();self.assertTrue(s._imu_is_ready())

    def test_normal_init_skips_stability_only_when_current_state_is_valid(self):
        s,snap=self.scheduler();s.imu_turn_settings['mode']='time_return'
        snap['fast'].update(native_initialized=True,imu_stable=False,source=1)
        self.assertTrue(s._imu_is_ready())
        snap['fast'].update(imu_ready=False,mode=3)
        self.assertFalse(s._imu_is_ready())
        snap['fast'].update(imu_ready=True,mode=1,frame_monotonic_ns=0,imu_monotonic_ns=0)
        self.assertFalse(s._imu_is_ready())

    def test_valid_imu_propagation_can_continue_and_start_without_visual_stability(self):
        s,snap=self.scheduler();s.imu_turn_settings['mode']='time_return'
        snap['fast'].update(native_initialized=True,imu_stable=False,imu_ready=True,mode=2,source=1)
        snap['frame'].update(pnp=0,integrated=1)
        self.assertTrue(s._imu_is_ready())
        s.state=STATE_AWAIT_GO
        s._begin_imu_init=lambda *a:self.fail('有效纯IMU传播不应重新初始化')
        for _ in range(10):s.poll_visual_guard()

    def test_motion_fault_is_not_hidden_by_native_initialized_and_stops_without_second_debounce(self):
        for reason in (7,8):
            s,snap=self.scheduler();s.state=STATE_AWAIT_GO;s.imu_turn_settings['mode']='time_return'
            snap['fast'].update(native_initialized=True,imu_ready=False,mode=3,guard_reason=reason)
            snap['frame']['success']=0
            calls=[];s._begin_imu_init=calls.append
            s.poll_visual_guard()
            self.assertEqual(calls,['guard'])
            self.assertFalse(s._imu_is_ready())

    def test_failed_output_is_not_usable_even_if_old_ready_flag_remains(self):
        s,snap=self.scheduler();snap['frame']['success']=0
        self.assertFalse(s._imu_is_ready())

    def test_other_tracker_or_stale_imu_never_authorizes_navigation(self):
        s,snap=self.scheduler();snap['fast']['tracker_id']=5
        self.assertFalse(s._imu_is_ready())
        snap['fast']['tracker_id']=3;snap['fast']['imu_monotonic_ns']=1
        self.assertFalse(s._imu_is_ready())

    def test_guard_restore_continues_same_path_and_same_goal(self):
        s,_=self.scheduler();s.idx=2;s._imu_result=dict(success=True,tracker_id=3)
        s._imu_continuation='guard';route={'references_xy':[(1,2)]}
        s._guard_resume=dict(route=route,directory=Path('/tmp/current-path'),resume_motion=True)
        s._start_nav_if_needed=lambda:None;calls=[];s._resume_segment=calls.append
        s._finish_imu_init()
        self.assertIs(s.current_route,route);self.assertEqual(calls,[2]);self.assertEqual(s.idx,2)

    def test_initial_wait_for_s_d_does_not_auto_start_after_restore(self):
        s,_=self.scheduler();s._imu_result=dict(success=True,tracker_id=3);s._imu_continuation='guard'
        s._guard_resume=dict(route={'references_xy':[(1,2)]},directory=Path('/tmp/path'),resume_motion=False)
        s._start_nav_if_needed=lambda:None;s._resume_segment=lambda i:self.fail('未按s/d，不能自动起步')
        s._finish_imu_init();self.assertEqual(s.state,STATE_AWAIT_GO)

    def test_manual_pause_invalidates_late_success(self):
        s,_=self.scheduler();s.state=STATE_IMU_INITIALIZING;s._imu_token='old'
        s._cancel_imu_init=lambda:setattr(s,'_imu_token',None)
        s._cancel_plan=lambda:None;s.stop_nav=lambda:True;s.send=lambda *a:True
        s.handle_user('pause')
        self.assertEqual(s.state,STATE_PAUSED)
        s._imu_results.put(dict(token='old',success=True,tracker_id=3))
        s.poll_imu_init();self.assertEqual(s.state,STATE_PAUSED)

    def test_quit_disallows_guard_recovery(self):
        s,_=self.scheduler();s._cancel_imu_init=lambda:None;s._cancel_plan=lambda:None
        s.handle_user('quit');s._begin_imu_init=lambda *a:self.fail('quit后不得恢复')
        s.state=STATE_SEGMENT;s.poll_visual_guard();self.assertTrue(s.done)

    def test_no_sru_mode_cannot_start_motor_bootstrap(self):
        s,snap=self.scheduler();s.sru_enabled=False;s.state=STATE_SEGMENT;snap['fast']['mode']=3
        s._begin_imu_init=lambda *a:self.fail('no-sru不应控制底盘')
        s.poll_visual_guard()

    def test_single_frame_outage_never_requests_bootstrap(self):
        s,snap=self.scheduler();s.state=STATE_AWAIT_GO
        s._begin_imu_init=lambda *a:self.fail('短暂缺帧不应初始化')
        for t in [0.,1.,2.,3.]:
            snap['fast'].update(mode=3,imu_ready=False,imu_stable=False)
            with patch('task_nav_scheduler.time.monotonic',return_value=t):s.poll_visual_guard()
            snap['fast'].update(mode=1,imu_ready=True,imu_stable=False)
            with patch('task_nav_scheduler.time.monotonic',return_value=t+.04):s.poll_visual_guard()

    def test_repeated_manual_go_while_unstable_keeps_waiting_without_spam(self):
        s,snap=self.scheduler();s.state=STATE_AWAIT_GO;snap['fast']['imu_stable']=False
        logs=[];s.log=logs.append;s._plan_failed=lambda *a:self.fail('短缺不应使任务失败')
        for _ in range(10):s._resume_segment(0)
        self.assertEqual(s.state,STATE_AWAIT_GO);self.assertEqual(len(logs),1)

    def test_release_waits_for_stability_without_repeating_success(self):
        s,snap=self.scheduler();s.state=STATE_IMU_RELEASE;s._imu_release_confirmed=True
        s._imu_deadline=time.monotonic()+8;s._imu_result=dict(success=True,tracker_id=3,source=2)
        s._imu_continuation='guard';s._guard_resume=dict(route={},directory=Path('/tmp/path'),resume_motion=False)
        s._start_nav_if_needed=lambda:None;logs=[];s.log=logs.append
        snap['fast']['imu_stable']=False
        for _ in range(5):s.poll_imu_init()
        self.assertEqual(s.state,STATE_IMU_RELEASE);self.assertEqual(len(logs),1)
        snap['fast']['imu_stable']=True;s.poll_imu_init()
        self.assertEqual(s.state,STATE_AWAIT_GO)

    def test_path_ready_is_retained_until_imu_stable(self):
        s,snap=self.scheduler();s.state=STATE_WAIT_PATH_READY;s.path_segment_id='segment'
        s.current_route=dict(scheduler={});sent=[]
        s.send=lambda child,text:sent.append(text) or True
        with tempfile.TemporaryDirectory() as directory:
            s.path_directory=Path(directory)
            event=dict(path='ready',session_id=s.session_id,segment_id='segment')
            snap['fast']['imu_stable']=False;s._handle_path_event(event)
            self.assertEqual(s.state,STATE_WAIT_PATH_READY);self.assertEqual(sent,[])
            snap['fast']['imu_stable']=True;s.poll_visual_guard()
            self.assertEqual(s.state,STATE_WAIT_PATH_RUNNING)
            self.assertIn('segment_start segment',sent)

    def test_planning_waits_through_short_outage_without_failing_task(self):
        s,snap=self.scheduler();snap['fast']['imu_stable']=False
        s.start_segment(2)
        self.assertEqual(s.state,STATE_PLANNING);self.assertEqual(s._pending_segment_start,2)
        calls=[];s.start_segment=calls.append;snap['fast']['imu_stable']=True
        s.poll_visual_guard()
        self.assertEqual(calls,[2]);self.assertIsNone(s._pending_segment_start)

    def test_continuous_fault_recovers_once_then_stops_retry_loop(self):
        s,snap=self.scheduler();s.state=STATE_AWAIT_GO
        snap['fast'].update(mode=3,imu_ready=False,imu_stable=False)
        recovered=[];failed=[]
        def begin(kind):recovered.append(kind);s.state=STATE_IMU_INITIALIZING
        def stop(reason):failed.append(reason);s.state=STATE_PAUSED
        s._begin_imu_init=begin;s._plan_failed=stop
        for stamp in [0.,.6]:
            with patch('task_nav_scheduler.time.monotonic',return_value=stamp):s.poll_visual_guard()
        self.assertEqual(recovered,['guard'])
        s.state=STATE_AWAIT_GO;snap['fast'].update(mode=1,imu_ready=True,imu_stable=True)
        with patch('task_nav_scheduler.time.monotonic',return_value=1.):s.poll_visual_guard()
        snap['fast'].update(mode=3,imu_ready=False,imu_stable=False)
        for stamp in [1.1,1.7,2.,3.]:
            with patch('task_nav_scheduler.time.monotonic',return_value=stamp):s.poll_visual_guard()
        self.assertEqual(recovered,['guard']);self.assertEqual(len(failed),1)

    def test_stable_again_prompts_manual_start_once(self):
        s,_=self.scheduler();s.state=STATE_AWAIT_GO;s._start_waiting_imu=True
        logs=[];s.log=logs.append
        for _ in range(10):s.poll_visual_guard()
        self.assertEqual(len(logs),1);self.assertEqual(s.state,STATE_AWAIT_GO)


class TimedRecoveryTests(unittest.TestCase):
    def worker(self,success_round):
        w=object.__new__(TurnWorker);w.token='test';w.tracker=3
        w.settings=validate_settings(dict(enabled=True,mode='time_return',yaw_rate=.6,right_start_s=3.8,right_step_s=.3))
        w.results=queue.Queue();w.bootstrap_enabled=True
        clock=[0.];rounds=[0];events=[];commands=[];returned=[]
        w.cancelled=SimpleNamespace(wait=lambda seconds:clock.__setitem__(0,clock[0]+seconds))
        def snapshot():
            now=time.monotonic_ns();ok=rounds[0]>=success_round
            return dict(tracker=3,error=None,frame={},fast=dict(tracker_id=3,imu_ready=ok,imu_stable=ok,mode=1,
                frame_monotonic_ns=now,imu_monotonic_ns=now,source=1))
        def check(*a):rounds[0]+=1;return snapshot()
        w.tick=lambda sender,rate,*a,**kw:commands.append(rate) or snapshot()
        w.watcher=SimpleNamespace(snapshot=snapshot)
        w.round_frame=check;w.log=lambda stream,kind,**kw:events.append(dict(kind=kind,**kw))
        w.lease=SimpleNamespace(transmit=lambda token,sender,rate:commands.append(rate))
        w.return_to_anchor=lambda sender,stream,r:returned.append(r)
        return w,clock,events,commands,returned

    def test_failed_rounds_do_not_return_success_returns_once(self):
        w,clock,events,commands,returned=self.worker(3)
        w.static_bootstrap=lambda *a:self.fail('第三轮已成功')
        result=dict(success=False)
        with patch('imu_turn_control.time.monotonic',side_effect=lambda:clock[0]):w.timed_rounds(None,None,result)
        self.assertEqual(returned,[3]);self.assertTrue(result['success'])
        right=[e['seconds'] for e in events if e['kind']=='turn_stage' and e['phase']=='right']
        self.assertEqual(len(right),3)
        for actual,expected in zip(right,[3.8,4.1,4.4]):self.assertAlmostEqual(actual,expected)
        self.assertEqual(set(commands),{-.6,0.,.6})

    def test_five_failed_rounds_bootstrap_then_return_once(self):
        w,clock,events,commands,returned=self.worker(999)
        order=[]
        def bootstrap(sender,stream,result):order.append('bootstrap');result.update(success=True,source=2)
        w.static_bootstrap=bootstrap
        w.return_to_anchor=lambda *a:order.append('return')
        original_tick=w.tick
        def tick(sender,rate,stream,phase,r,**kwargs):
            s=original_tick(sender,rate,stream,phase,r)
            if phase=='final_stability':s['fast'].update(imu_ready=True,imu_stable=True)
            return s
        w.tick=tick;result=dict(success=False)
        with patch('imu_turn_control.time.monotonic',side_effect=lambda:clock[0]):w.timed_rounds(None,None,result)
        self.assertEqual(order,['bootstrap','return']);self.assertEqual(result['round'],5)

    def test_native_initialization_interrupts_excitation_and_goes_to_return(self):
        w,clock,events,commands,returned=self.worker(999)
        w.watcher.snapshot=lambda:dict(tracker=3,error=None,frame={},fast=dict(tracker_id=3,native_initialized=True))
        w.round_frame=lambda *a:self.fail('正常初始化已完成，不应继续等轮末')
        result={}
        with patch('imu_turn_control.time.monotonic',side_effect=lambda:clock[0]):w.timed_rounds(None,None,result)
        self.assertEqual(returned,[1]);self.assertEqual(clock[0],0.)
        self.assertTrue(result['success']);self.assertEqual(result['source'],1)

    def test_return_selects_shortest_direction_instead_of_always_left(self):
        w=object.__new__(TurnWorker);w.settings=validate_settings(dict(enabled=True,mode='time_return',yaw_rate=.6))
        w.tick=lambda *a:dict(fast=dict(angle_deg=120.))
        calls=[];w.turn_to=lambda *a,**kw:calls.append(kw) or 2.
        w.return_to_anchor(None,None,1)
        self.assertLess(calls[0]['direction'],0.)

    def test_recovery_is_debounced_and_not_repeated_until_long_stability(self):
        gate=RecoveryGate()
        self.assertEqual(gate.observe('a',False,False,0.),'waiting')
        self.assertEqual(gate.observe('a',False,False,.5),'recover')
        self.assertEqual(gate.observe('a',True,True,1.),'ready')
        self.assertEqual(gate.observe('a',False,False,2.),'waiting')
        self.assertEqual(gate.observe('a',False,False,2.6),'blocked')
        gate.observe('a',True,True,3.);gate.observe('a',True,True,13.1)
        gate.observe('a',False,False,14.)
        self.assertEqual(gate.observe('a',False,False,14.6),'recover')


if __name__=='__main__':unittest.main()
