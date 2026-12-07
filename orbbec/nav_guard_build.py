"""Instrument the verified tracker copy; the installed library stays untouched."""
from pathlib import Path


def once(source, old, new):
    if source.count(old)!=1:
        raise RuntimeError('保护插入点不唯一：'+old[:100])
    return source.replace(old,new)


def instrument(source, here):
    source='#include "'+str(Path(here)/'nav_imu_guard.hpp')+'"\n'+source
    # The diagnostics header must precede the guard (its fallback recorder is used).
    line='#include "'+str(Path(here)/'imu_height_native.hpp')+'"\n'
    source=source.replace(line,'',1)
    source=line+source
    source=once(source,'void SolverSfMInertial::reset() {',
                'void SolverSfMInertial::reset() {\n  nav_imu_guard::reset();')
    marker='  std::optional<Vector3T> maybe_gravity = map_.get_gravity();'
    source=once(source,marker,marker+'''
  if (nav_imu_guard::enabled()) {
    if (nav_imu_guard::begin(time_ns, prev_pose_ts_ns, prev_pose, maybe_gravity)) {
      map_.set_gravity(*maybe_gravity);
      prev_pose.preintegration.SetNewBias(prev_pose.gyro_bias, prev_pose.acc_bias);
      prev_pose.preintegration.Reintegrate(calib_);
      last_frame_preint_.SetNewBias(prev_pose.gyro_bias, prev_pose.acc_bias);
      last_frame_preint_.Reintegrate(calib_);
      curr_pose = prev_pose;
      last_valid_pose = prev_pose;
      integ_kf = prev_pose;
    }
    if (nav_imu_guard::use_imu()) { imu_state = StateMachine::State::Ok; }
  }
''')
    start=source.index('    if (imu_state == StateMachine::State::Ok) {')
    end=source.index('\n  imu_height_diag::after_pnp(',start)
    # Preserve the old path byte-for-byte inside the disabled branch.
    old=source[start:end]
    assert old.endswith('  }\n')
    dispatch=old[:-4]
    guarded='''    if (!nav_imu_guard::enabled()) {
'''+dispatch+'''    } else {
      sba_imu::Pose visual_previous = prev_pose;
      sba_imu::Pose visual_current = prev_pose;
      const double visual_start = imu_height_diag::clock_ms();
      const bool visual_ok = runStereoPnP(stereo_pnp_, pnp_landmarks_, obs_vector_, landmark_buffer_,
                                         imu_from_rig, solver_settings.inertial_stereo_pnp,
                                         visual_previous, visual_current);
      imu_height_diag::visual(visual_current, visual_ok, 2, imu_height_diag::clock_ms()-visual_start);
      const bool reject = nav_imu_guard::observe(time_ns, prev_pose_ts_ns, prev_pose,
                                               visual_current, visual_ok, imu_from_rig);
      if (!reject) {
        if (imu_state == StateMachine::State::Ok) {
          sba_imu::Pose trial_previous = prev_pose;
          sba_imu::Pose trial_current = curr_pose;
          imu_height_diag::prior_before(trial_previous);
          const bool trial_ok = runInertialPnP(calib_, inertial_pnp_, pnp_landmarks_, obs_vector_, rig_,
                                              *maybe_gravity, solver_settings.imu_pnp,
                                              trial_previous, trial_current);
          pnp_result = nav_imu_guard::accept_solution(prev_pose, trial_current,
                                                     time_ns-prev_pose_ts_ns, trial_ok);
          if (pnp_result) {
            prev_pose = trial_previous;
            curr_pose = trial_current;
            imu_height_diag::factors_after(trial_previous,trial_current,true);
          }
        } else {
          pnp_result = visual_ok;
          if (pnp_result) {
            curr_pose = visual_current;
            curr_pose.gyro_bias = prev_pose.gyro_bias;
            curr_pose.acc_bias = prev_pose.acc_bias;
            if (!is_first_run) {
              const float dt=static_cast<float>((time_ns-prev_pose_ts_ns)*1e-9);
              curr_pose.velocity=(prev_pose.w_from_imu*curr_pose.w_from_imu.inverse()).translation()/dt;
            } else { curr_pose.velocity.setZero(); }
          }
        }
      }
      if (nav_imu_guard::suppress_updates() && !nav_imu_guard::use_imu()) {
        nav_imu_guard::need_bootstrap();
      }
    }
  }
'''
    source=source[:start]+guarded+source[end:]
    # The guard already recorded the real visual-only candidate, including one
    # it rejected. Do not overwrite it with the final guarded PnP result.
    source=once(source,
        'imu_height_diag::after_pnp(curr_pose, pnp_result, static_cast<int>(obs_vector_.size()), imu_state != StateMachine::State::Ok);',
        'imu_height_diag::after_pnp(curr_pose, pnp_result, static_cast<int>(obs_vector_.size()), '
        '!nav_imu_guard::enabled() && imu_state != StateMachine::State::Ok);')
    source=once(source,'    imu_sm_.on_event(event, time_ns, is_keyframe,',
        '    if (!nav_imu_guard::enabled() || !nav_imu_guard::suppress_updates() || !no_drops) {\n'
        '    imu_sm_.on_event(event, time_ns, is_keyframe,')
    source=once(source,'                     solver_settings.sm);  // estimates gravity and biases through callback',
        '                     solver_settings.sm);  // estimates gravity and biases through callback\n    }')
    old='  if (!map_.empty()) {\n    auto recent_map = map_.get_recent_submap(1);'
    if source.count(old)!=2:
        raise RuntimeError('关键帧/后台反馈隔离插入点变化')
    source=source.replace(old,'  if (!map_.empty() && (!nav_imu_guard::enabled() || !nav_imu_guard::suppress_updates())) {\n'
                              '    auto recent_map = map_.get_recent_submap(1);')
    old='''  if (integrated) {
    integ_kf.predict_pose(*maybe_gravity, integ_kf.preintegration, curr_pose);
    imu_height_diag::fallback(curr_pose, integ_kf);
    TraceDebug("Pose was integrated!");
  }'''
    source=once(source,old,'''  if (integrated) {
    if (nav_imu_guard::enabled()) {
      integrated = no_drops && nav_imu_guard::propagate(time_ns,calib_,imu_storage_,curr_pose);
      if (!integrated) { nav_imu_guard::need_bootstrap(); }
    } else {
      integ_kf.predict_pose(*maybe_gravity, integ_kf.preintegration, curr_pose);
      imu_height_diag::fallback(curr_pose, integ_kf);
    }
    TraceDebug("Pose was integrated!");
  }''')
    source=once(source,'  if (pnp_result || imu_state == StateMachine::State::Ok) {',
        '  if (pnp_result || (imu_state == StateMachine::State::Ok && (!nav_imu_guard::enabled() || integrated))) {')
    source=once(source,'  if (frameState == sof::FrameState::Key && !integrated) {',
        '  if (frameState == sof::FrameState::Key && !integrated &&\n'
        '      (!nav_imu_guard::enabled() || !nav_imu_guard::suppress_updates())) {')
    marker='  imu_height_diag::finish(prev_pose, static_cast<int>(imu_sm_.state()), integrated, !lost);'
    source=once(source,marker,'''  nav_imu_guard::finish(time_ns,prev_pose,map_.get_gravity(),
                         imu_sm_.state()==StateMachine::State::Ok,no_drops,pnp_result,integrated,!lost);
'''+marker)
    return source


def instrument_odometry(source):
    # Keep the false return and zero delta: an unavailable pose is never valid.
    # Only suppress the destructive reset for this frame's explicit guard state.
    source='#include <cstdint>\nextern "C" int cuvslam_guard_preserve_state(int64_t);\n'+source
    return once(source,'  if (!have_pose) {\n    reset();',
                '  if (!have_pose) {\n    if (!cuvslam_guard_preserve_state(timestamp)) { reset(); }')
