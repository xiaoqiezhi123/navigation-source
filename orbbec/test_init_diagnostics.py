"""Passive initialization logging regressions, CPU-only and no device imports."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest
import init_diagnostics as diag
import init_diagnostics_build as build

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def sample():
    data={k:0 for k in diag.INT_FIELDS+diag.FLOAT_FIELDS}
    data.update({k:[0,0,0] for k in diag.VECTOR_FIELDS})
    data.update(tracker_id=3,timestamp_ns=100,required_keyframes=20,required_span_ns=2_000_000_000,
        max_window_ns=25_000_000_000,reset_timeout_ns=1_000_000_000,imu_frequency=200,
        callback_status=0,basic_status=-1,linear_status=-1,sba_status=-1,keyframe_reason=-1,
        window_timestamps=[],map_keyframes=[],sm_called=1,selector_seen=1)
    frame=dict(state_before=0,state_after=0,visual_valid=1,guard_reason=0,success=1,sample_count=8)
    return frame,data

class ReporterTests(unittest.TestCase):
    def run_record(self,frame,data,reporter=None,now=6_000_000_000):
        reporter=reporter or diag.InitReporter();events=[]
        text=reporter.process(frame,data,lambda kind,**kw:events.append(dict(kind=kind,**kw)),now)
        return reporter,events,text

    def test_visual_not_attempted_and_fused_failure_are_not_visual_failure(self):
        frame,data=sample();frame.update(visual_attempted=0,visual_valid=0)
        _,events,_=self.run_record(frame,data)
        logged=next(e for e in events if e['kind']=='init_frame')
        self.assertIsNone(logged['visual_ok']);self.assertIsNone(logged['visual_rejected'])
        frame.update(visual_attempted=1,visual_valid=1,guard_reason=2)
        _,events,_=self.run_record(frame,data)
        logged=next(e for e in events if e['kind']=='init_frame')
        self.assertEqual(logged['visual_ok'],1);self.assertFalse(logged['visual_rejected'])
        self.assertTrue(logged['fusion_result_rejected'])

    def test_clearing_preserves_before_snapshot_and_actual_sample_evidence(self):
        frame,data=sample();data.update(window_before=17,clear_before=17,clear_reason=2,
            span_before_ns=6_200_000_000,expected_samples=13.3,missing_ratio=.249)
        _,events,text=self.run_record(frame,data)
        event=next(e for e in events if e['kind']=='init_window')
        self.assertEqual(event['before'],17);self.assertEqual(event['after'],0)
        self.assertEqual(event['span_before_ns'],6_200_000_000)
        self.assertEqual(event['actual_samples'],8);self.assertIn('IMU覆盖不足',text)

    def test_first_frame_reset_not_reported_as_repeated_tracking_timeout(self):
        frame,data=sample();data['reset_reason']=2
        _,_,text=self.run_record(frame,data)
        self.assertIn('首帧无历史',text);self.assertNotIn('连续失败超时',text)

    def test_callback_entry_and_map_rejection_are_distinct_from_no_attempt(self):
        frame,data=sample();data.update(callback_entered=1,callback_status=1,callback_map_count=17,callback_required=20)
        _,events,text=self.run_record(frame,data)
        solve=next(e for e in events if e['kind']=='init_solve')
        self.assertEqual(solve['basic_status'],-1);self.assertIn('地图关键帧不足',text)

    def test_sba_failure_is_retained_even_if_normal_initialization_succeeds(self):
        frame,data=sample();frame['state_after']=2
        data.update(callback_entered=1,callback_status=3,basic_status=1,linear_status=0,mean_acc_fallback=1,sba_status=0)
        reporter,events,_=self.run_record(frame,data)
        done=next(e for e in events if e['kind']=='init_completed')
        self.assertEqual(done['sba_status'],0);self.assertEqual(done['mean_acc_fallback'],1)
        self.assertIsNone(reporter.process(dict(state_before=2,state_after=2),data|{'callback_entered':0},lambda *a,**k:None,10_000_000_000))

    def test_guard_skipped_state_machine_does_not_present_zero_as_current_window(self):
        frame,data=sample();data.update(window_after=17,span_after_ns=5_000_000_000,keyframe_span_ns=4_000_000_000)
        reporter,_,_=self.run_record(frame,data)
        data.update(sm_called=0,window_after=0);frame['guard_reason']=1
        _,events,text=self.run_record(frame,data,reporter,12_000_000_000)
        self.assertIn('本帧未送入初始化状态机',text);self.assertIn('17/20',text);self.assertIn('上次有效记录',text)
        self.assertFalse(any(e['kind']=='init_window' for e in events))

    def test_keyframe_selected_but_not_inserted_is_visible(self):
        frame,data=sample();data.update(keyframe_selected=1,keyframe_reason=3,map_inserted=0)
        _,events,_=self.run_record(frame,data)
        event=next(e for e in events if e['kind']=='init_keyframe')
        self.assertEqual(event['selected'],1);self.assertEqual(event['inserted'],0)

    def test_unchanged_frames_do_not_repeat_window_arrays_or_terminal_output(self):
        frame,data=sample();data.update(window_after=3)
        reporter,_,_=self.run_record(frame,data)
        _,events,text=self.run_record(frame,data,reporter,6_100_000_000)
        self.assertIsNone(text);self.assertFalse(any(e['kind']=='init_window' for e in events))
        self.assertNotIn('window_timestamps',next(e for e in events if e['kind']=='init_frame'))

    def test_map_check_reject_does_not_publish_unread_pose_as_zero(self):
        record=diag.InitRecord();record.abi=1;record.callback_status=1;record.callback_map_saved=1
        record.map_keyframes[0].timestamp_ns=123
        class API:
            @staticmethod
            def cuvslam_init_diagnostics_read(out,size):
                self.assertEqual(size,ctypes.sizeof(record))
                ctypes.memmove(out,ctypes.byref(record),size);return 1
        result=diag.read_native(API())
        self.assertIsNone(result['map_keyframes'][0]['position'])
        self.assertIsNone(result['map_keyframes'][0]['observations'])
        self.assertEqual(result['map_keyframes'][0]['timestamp_ns'],123)

    def test_initial_empty_reset_does_not_count_as_lost_keyframe_progress(self):
        frame,data=sample();data.update(clear_reason=1,clear_before=0,reset_reason=2)
        reporter,_,_=self.run_record(frame,data)
        self.assertEqual(reporter.counts['clears'],0)

    def test_reinitialization_in_same_tracker_starts_new_epoch(self):
        frame,data=sample();frame['state_after']=2;data.update(callback_entered=1,callback_status=3)
        reporter,_,_=self.run_record(frame,data)
        frame.update(state_before=2,state_after=0);data.update(callback_entered=0,reset_reason=3)
        _,events,_=self.run_record(frame,data,reporter,12_000_000_000)
        restarted=next(e for e in events if e['kind']=='init_restarted')
        self.assertEqual(restarted['init_epoch'],2);self.assertFalse(reporter.done)

class NativeSelectorTests(unittest.TestCase):
    def test_selector_behavior_unchanged_and_private_abi_matches(self):
        original=(ROOT/'libs/sof/kf_selector.cpp').read_text()
        includes=['-I'+str(p) for p in [HERE,ROOT/'libs',ROOT/'build/_deps/eigen-src',ROOT/'build/_deps/circularbuffer-src',Path('/usr/local/cuda/include')]]
        main='''
#include "imu_height_native.hpp"
#include "sof/kf_selector.h"
#include "odometry/svo_config.h"
#include <cassert>
#include <iostream>
using namespace cuvslam;using namespace cuvslam::sof;
int main() {
 cuvslam_height_context(3);odom::KeyFrameSettings settings;KFSelector selector(settings);
 TracksVector last;std::vector<Vector2T> points(3,Vector2T::Zero());last.add(0,points);TracksVector current=last;
 const auto check=[&](int reason,bool expected,int64_t now) {
   init_trace::context(3);bool result=selector.select(current,now,last,1000000000,settings);
   assert(result==expected);
#ifdef TRACE_ON
   assert(init_trace::data.keyframe_reason==reason);assert(init_trace::data.keyframe_selected==expected);
#endif
   std::cout<<result;
 };
 check(1,true,1000000000);check(0,false,1100000000);
 current.kill(0);current.kill(1);check(3,true,1200000000);
 current.kill(2);check(2,true,1300000000);
 settings.override_frame_selection=false;check(6,false,1400000000);
 settings.override_frame_selection=true;check(5,true,1500000000);
 settings.override_frame_selection.reset();current=last;check(4,true,62000000000);
 std::cout<<" "<<sizeof(init_trace::Record)<<"\\n";
}
'''
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);(d/'main.cpp').write_text(main);outputs=[]
            for traced in (False,True):
                source=d/('traced.cpp' if traced else 'base.cpp');source.write_text(build.selector(original) if traced else original)
                executable=d/('traced' if traced else 'base')
                subprocess.run(['/usr/bin/c++','-std=c++17','-O0',*includes,*(['-DTRACE_ON'] if traced else []),str(source),str(d/'main.cpp'),'-o',str(executable)],check=True)
                outputs.append(subprocess.check_output([str(executable)],text=True))
            self.assertEqual(outputs[0],outputs[1]);self.assertEqual(int(outputs[1].split()[1]),ctypes.sizeof(diag.InitRecord))

if __name__=='__main__':unittest.main()
