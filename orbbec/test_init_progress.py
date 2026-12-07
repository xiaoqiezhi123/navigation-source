"""CPU-only regressions for return tolerance and native init progress."""
import importlib.util
from pathlib import Path
import queue
import re
import shlex
import subprocess
import tempfile
import types
import unittest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

class InitProgressTests(unittest.TestCase):
    def test_return_overshoot_is_warning(self):
        module=load(Path('/home/amov/navside_real/NavSide_log/Navside-9.1/navside/imu_turn_control.py'),'turn_control_test')
        cls=next(v for v in vars(module).values() if isinstance(v,type) and hasattr(v,'return_to_anchor'))
        for error in (10.4411031012,13.29084677,-18.,7.):
            obj=cls.__new__(cls)
            obj.settings={'yaw_rate':.6,'angle_tolerance_deg':10}
            obj.token='test';obj.results=queue.Queue();logs=[]
            obj.tick=lambda *a,**k:{'fast':{'angle_deg':20}}
            obj.turn_to=lambda *a,**k:error
            obj.log=lambda *a,**k:logs.append((a,k))
            obj.return_to_anchor(None,None,1)
            self.assertEqual(obj.results.empty(),abs(error)<=10)
            if abs(error)>10:self.assertTrue(obj.results.get()['return_warning'])

    def test_native_progress_counts_and_reset_reasons(self):
        builder=load(HERE/'build_imu_height_native.py','progress_builder')
        flags=(ROOT/'build_sym/libs/pipelines/CMakeFiles/pipelines.dir/flags.make').read_text()
        args=[]
        for name in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS'):
            args.extend(shlex.split(re.search(r'^'+name+r' = (.*)$',flags,re.M)[1]))
        args=[arg for arg in args if arg!='-DNDEBUG']
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory)
            (d/'state.cpp').write_text(builder.instrument_state_machine((ROOT/'libs/pipelines/tracker_state_machine.cpp').read_text()))
            (d/'main.cpp').write_text('''
#define IMU_HEIGHT_NO_EXPORTS
#include "'''+str(HERE/'imu_height_native.hpp')+'''"
#include "pipelines/tracker_state_machine.h"
#include <cassert>
using namespace cuvslam::pipelines;
int main() {
  imu_height_diag::active=true;
  StateMachine sm; StateMachineSettings s;
  int attempts=0;sm.set_gravity_init_fn([&](size_t){++attempts;return true;});
  for(int i=0;i<19;++i) sm.on_event(StateMachine::Event::FrameOk,1000000000LL+i*120000000LL,true,s);
  assert(attempts==0);assert(imu_height_diag::record.init_keyframes==19);
  assert(init_trace::data.window_after==19 && init_trace::data.keyframe_span_ns==2160000000LL);
  sm.on_event(StateMachine::Event::FrameOk,3280000000LL,true,s);
  assert(attempts==1);assert(sm.state()==StateMachine::State::Ok);
  assert(imu_height_diag::record.init_keyframes==20);
  assert(imu_height_diag::record.init_span_ns==2280000000LL);
  sm.reset();sm.on_event(StateMachine::Event::FrameOk,4000000000LL,true,s);
  sm.on_event(StateMachine::Event::FrameFailed,4030000000LL,false,s);
  assert(imu_height_diag::record.init_clear_reason==1);
  assert(init_trace::data.clear_before==1 && init_trace::data.clear_reason==1 && init_trace::data.window_after==0);
  assert(imu_height_diag::record.init_keyframes==0);
  sm.on_event(StateMachine::Event::FrameOk,4060000000LL,true,s);
  sm.on_event(StateMachine::Event::FrameDropped,4090000000LL,false,s);
  assert(imu_height_diag::record.init_clear_reason==2);
  sm.on_event(StateMachine::Event::FrameFailed,6000000000LL,false,s);
  assert(imu_height_diag::record.init_clear_reason==3);
  assert(init_trace::data.reset_reason==3);
  // Current-to-first time and actual first-to-last keyframe span differ on a non-keyframe.
  StateMachine other;StateMachineSettings settings;
  settings.min_num_kf_for_gravity=100;settings.max_time_period_ns=300000000;
  init_trace::context(3);other.on_event(StateMachine::Event::FrameOk,1000000000LL,true,settings);
  init_trace::context(3);other.on_event(StateMachine::Event::FrameOk,1100000000LL,true,settings);
  init_trace::context(3);other.on_event(StateMachine::Event::FrameOk,1200000000LL,false,settings);
  assert(init_trace::data.span_after_ns==200000000 && init_trace::data.keyframe_span_ns==100000000);
  init_trace::context(3);other.on_event(StateMachine::Event::FrameOk,1500000000LL,true,settings);
  assert(init_trace::data.evicted==2 && init_trace::data.window_before==2 && init_trace::data.window_after==1);
  assert(init_trace::data.window_saved==1 && init_trace::data.window_timestamps[0]==1500000000LL);
}
''')
            subprocess.run(['/usr/bin/c++','-I'+str(ROOT/'libs'),*args,str(d/'state.cpp'),str(d/'main.cpp'),'-o',str(d/'check')],check=True,capture_output=True)
            subprocess.run([str(d/'check')],check=True)

if __name__=='__main__':unittest.main()
