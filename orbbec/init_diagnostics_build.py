"""Passive hooks applied to private source copies; preserve all decision conditions."""
from pathlib import Path

HERE=Path(__file__).resolve().parent

def once(source,old,new):
    if source.count(old)!=1:raise RuntimeError('初始化详细诊断插入点不唯一：'+old[:120])
    return source.replace(old,new)

def prefix(source):
    return '#define IMU_HEIGHT_NO_EXPORTS\n#include "'+str(HERE/'imu_height_native.hpp')+'"\n'+source

def track(source):
    source=once(source,'  auto gravity_estimation_callback = [this](size_t num_kfs) {',
      '''  auto gravity_estimation_callback = [this](size_t num_kfs) {
    init_trace::Timer init_callback_timer(init_trace::data.callback_wall_ms,init_trace::data.callback_cpu_ms);
    if (init_trace::active()) { ++init_trace::data.callback_entered;init_trace::data.callback_required=num_kfs;init_trace::data.sba_enabled=enable_imu_sba_init_;init_trace::data.sba_gpu=imu_init_bundler_.uses_gpu(); }''')
    source=once(source,'    if (recent_map.consecutive_keyframes.size() < num_kfs) {',
      '''    if (init_trace::active()) {
      auto& trace=init_trace::data;
      trace.callback_map_count=recent_map.consecutive_keyframes.size();
      trace.callback_map_saved=std::min<int64_t>(trace.callback_map_count,init_trace::kCapacity);
      trace.callback_map_omitted=trace.callback_map_count-trace.callback_map_saved;
      for (int i=0;i<trace.callback_map_saved;++i) {
        const auto& k=recent_map.consecutive_keyframes[i];auto& out=trace.map_keyframes[i];
        out.timestamp_ns=k.keyframe->time_ns();
        out.sample_count=k.preintegration?k.preintegration->size():0;
        out.preintegration_s=k.preintegration?k.preintegration->GetDeltaT_s():0.;
        // Pose is captured from the existing gravity_cache snapshot below.
      }
    }
    if (recent_map.consecutive_keyframes.size() < num_kfs) {
      if (init_trace::active()) { init_trace::data.callback_status=1; }''')
    source=once(source,'kf.preintegration ? *kf.preintegration : IMUPreintegration()});',
      '''kf.preintegration ? *kf.preintegration : IMUPreintegration()});
      if (init_trace::active() && gravity_cache.size()<=init_trace::kCapacity) {
        imu_height_diag::vec(init_trace::data.map_keyframes[gravity_cache.size()-1].position,gravity_cache.back().w_from_imu.translation());
      }''')
    source=once(source,'    if (imu_init_result) {',
      '''    if (init_trace::active()) {
      init_trace::data.basic_status=imu_init_result;
      init_trace::data.callback_status=imu_init_result?3:2;
      if (!gravity_cache.empty()) { init_trace::pose(gravity_cache.back(),true); }
      imu_height_diag::vec(init_trace::data.basic_gravity,Rgravity*optimizer_.get_default_gravity());
      for (int i=0;i<init_trace::data.callback_map_saved;++i) {
        init_trace::data.map_keyframes[i].observations=observations_per_kf[i].size();
      }
    }
    if (imu_init_result) {''')
    source=once(source,'        // update biases, velocities, and preintegrations per-keyframe from SBA-refined results.',
      '''        init_trace::Timer init_update_timer(init_trace::data.update_wall_ms,init_trace::data.update_cpu_ms);
        // update biases, velocities, and preintegrations per-keyframe from SBA-refined results.''')
    source=once(source,'  if (!bundler.solve(problem)) {',
      '''  bool init_sba_solved;
  {
    init_trace::Timer init_sba_timer(init_trace::data.sba_wall_ms,init_trace::data.sba_cpu_ms);
    init_sba_solved=bundler.solve(problem);
  }
  if (init_trace::active()) {
    auto& t=init_trace::data;t.sba_status=init_sba_solved;t.sba_iterations=problem.iterations;
    t.sba_limit=problem.max_iterations;t.sba_initial_cost=problem.initial_cost;
    t.sba_points=problem.points.size();t.sba_observations=problem.observation_xys.size();t.sba_fixed=problem.num_fixed_key_frames;
    if (init_sba_solved && !problem.rig_poses.empty()) { init_trace::pose(problem.rig_poses.back(),false); }
  }
  if (!init_sba_solved) {''')
    source=once(source,'  TraceMessage("init_sba: max_delta pos=%.4f vel=%.4f acc_bias=%.4f", max_pos_diff, max_vel_diff, max_acc_diff);',
      '''  if (init_trace::active()) {
    init_trace::data.sba_max_position_delta=max_pos_diff;
    init_trace::data.sba_max_velocity_delta=max_vel_diff;
    init_trace::data.sba_max_acc_bias_delta=max_acc_diff;
  }
  TraceMessage("init_sba: max_delta pos=%.4f vel=%.4f acc_bias=%.4f", max_pos_diff, max_vel_diff, max_acc_diff);''')
    source=once(source,'  bool no_drops = check_imu_drops(prev_pose.preintegration, calib_, prev_pose_ts_ns, time_ns);',
      '''  bool no_drops = check_imu_drops(prev_pose.preintegration, calib_, prev_pose_ts_ns, time_ns);
  if (init_trace::active()) {
    init_trace::settings(solver_settings.sm);
    init_trace::data.map_before=init_trace::data.map_after=map_.size();
    init_trace::data.imu_healthy=no_drops;
  }''')
    source=once(source,'                      obs_vector_, tr_landmarks);',
      '''                      obs_vector_, tr_landmarks);
    if (init_trace::active()) { init_trace::data.map_inserted=1;init_trace::data.map_after=map_.size(); }''')
    return source

def state_machine(source):
    source=once(source,'  switch (e) {',
      '''  if (init_trace::active()) {
    init_trace::data.sm_called=1;init_trace::data.sm_event=static_cast<int>(e);init_trace::data.sm_keyframe=is_keyframe;
    init_trace::settings(s);init_trace::window(keyframe_timeline_,ts_ns,true);
  }
  switch (e) {''')
    source=once(source,'        keyframe_timeline_.clear();',
      '''        if (init_trace::active()) {
          init_trace::data.clear_before=keyframe_timeline_.size();
          init_trace::data.clear_reason=e==Event::FrameDropped?2:1;
        }
        keyframe_timeline_.clear();''')
    source=once(source,'      keyframe_timeline_.pop_front();',
      '''      if (init_trace::active()) { ++init_trace::data.evicted; }
      keyframe_timeline_.pop_front();''')
    source=once(source,'void StateMachine::reset() {',
      '''void StateMachine::reset() {
  if (init_trace::active()) { init_trace::data.reset_reason=1; }''')
    source=once(source,'        reset();',
      '''        const bool init_trace_first=last_successful_frame_time_ns_<0;
        reset();
        if (init_trace::active()) { init_trace::data.reset_reason=init_trace_first?2:3; }''')
    source=source.replace('return state_;','init_trace::window(keyframe_timeline_,ts_ns,false); return state_;')
    return source

def selector(source):
    start=source.index('bool KFSelector::select(');end=source.index('void KFSelector::reset()',start)
    text=source[start:end]
    text=once(text,'  assert(IsSorted(cur_frame_tracks));',
      '''  assert(IsSorted(cur_frame_tracks));
  if (init_trace::active()) {
    auto& d=init_trace::data;d.selector_seen=1;d.selector_timestamp_ns=current_timestamp_ns;
    d.current_tracks=cur_frame_tracks.get_num_alive();d.last_tracks=last_kf_tracks.get_num_alive();
    d.last_keyframe_ns=last_kf_timestamp;d.survivor_threshold=kf_settings.survivor_from_last;
    d.keyframe_max_interval_s=kf_settings.max_timedelta_between_kfs_s;d.keyframe_reason=0;
  }''')
    text=once(text,'    return *override_frame_selection;',
      '''    if (init_trace::active()) {
      init_trace::data.keyframe_selected=*override_frame_selection;
      init_trace::data.keyframe_reason=*override_frame_selection?5:6;
    }
    return *override_frame_selection;''')
    text=once(text,'    return true;                // all tracks are dead, need new keyframe ASAP',
      '''    if (init_trace::active()) { init_trace::data.keyframe_selected=1;init_trace::data.keyframe_reason=1; }
    return true;                // all tracks are dead, need new keyframe ASAP''')
    text=once(text,'  if (n_survivors_from_last == 0) {',
      '''  if (init_trace::active()) { init_trace::data.survivors=n_survivors_from_last; }
  if (n_survivors_from_last == 0) {
    if (init_trace::active()) { init_trace::data.keyframe_selected=1;init_trace::data.keyframe_reason=2;init_trace::data.survivor_percent=0.; }''')
    text=once(text,'  if (CalcSurvivorTracksPercentage(last_kf_tracks, n_survivors_from_last) < kf_settings.survivor_from_last) {',
      '''  const float init_survivor_percent=CalcSurvivorTracksPercentage(last_kf_tracks,n_survivors_from_last);
  if (init_trace::active()) { init_trace::data.survivor_percent=init_survivor_percent; }
  if (init_survivor_percent < kf_settings.survivor_from_last) {
    if (init_trace::active()) { init_trace::data.keyframe_selected=1;init_trace::data.keyframe_reason=3; }''')
    text=once(text,'  if (current_timestamp_ns - last_kf_timestamp > kf_settings.max_timedelta_between_kfs_s * 1e9) {',
      '''  if (current_timestamp_ns - last_kf_timestamp > kf_settings.max_timedelta_between_kfs_s * 1e9) {
    if (init_trace::active()) { init_trace::data.keyframe_selected=1;init_trace::data.keyframe_reason=4; }''')
    return prefix(source[:start]+text+source[end:])

def optimizer(source):
    start=source.index('bool InertialOptimizer::optimize_inertial(');end=source.index('bool InertialOptimizer::OptimizeInertialAdaptive(',start)
    text=source[start:end]
    text=once(text,'  TRACE_EVENT ev = profiler_domain_.trace_event("optimize_inertial");',
      '''  TRACE_EVENT ev = profiler_domain_.trace_event("optimize_inertial");
  init_trace::Timer init_basic_timer(init_trace::data.basic_wall_ms,init_trace::data.basic_cpu_ms);''')
    text=once(text,'  Vector3T gyro_bias = SolveGyroBias(poses);',
      '''  Vector3T gyro_bias;
  { init_trace::Timer timer(init_trace::data.gyro_wall_ms,init_trace::data.gyro_cpu_ms);
    gyro_bias=SolveGyroBias(poses); }''')
    text=once(text,'  bool linear_ok = LinearAlignment(poses, gyro_bias, Rgravity, acc_bias);',
      '''  bool linear_ok;
  { init_trace::Timer timer(init_trace::data.linear_wall_ms,init_trace::data.linear_cpu_ms);
    linear_ok=LinearAlignment(poses,gyro_bias,Rgravity,acc_bias); }
  if (init_trace::active()) { init_trace::data.linear_status=linear_ok;init_trace::data.mean_acc_fallback=!linear_ok; }''')
    text=once(text,'  RefineGravity(poses, gyro_bias, Rgravity, acc_bias);',
      '''  { init_trace::Timer timer(init_trace::data.refine_wall_ms,init_trace::data.refine_cpu_ms);
    RefineGravity(poses,gyro_bias,Rgravity,acc_bias); }''')
    text=once(text,'  if (initial_cost < 1e-5) {',
      '''  if (init_trace::active()) { init_trace::data.lm_initial_cost=initial_cost;init_trace::data.lm_final_cost=initial_cost;init_trace::data.lm_limit=15; }
  if (initial_cost < 1e-5) {
    if (init_trace::active()) { init_trace::data.lm_stop=1; }''')
    text=once(text,'    ++num_iterations;',
      '''    ++num_iterations;
    if (init_trace::active()) { init_trace::data.lm_iterations=num_iterations; }''')
    text=text.replace('      current_cost = cost;',
      '''      current_cost = cost;
      if (init_trace::active()) { init_trace::data.lm_stop=2; }''',1)
    text=once(text,'  // Always commit the best available biases:',
      '''  if (init_trace::active()) {
    init_trace::data.lm_final_cost=current_cost;
    if (!init_trace::data.lm_stop) { init_trace::data.lm_stop=3; }
  }
  // Always commit the best available biases:''')
    source=source[:start]+text+source[end:]
    # Reject diagnostics for the linear solver's exact existing return sites.
    a=source.index('bool InertialOptimizer::LinearAlignment(');b=source.index('void InertialOptimizer::RefineGravity(',a)
    text=source[a:b]
    text=once(text,'    TraceWarning("LinearAlignment: solver produced NaN/Inf, system is under-constrained");',
      '''    if (init_trace::active()) { init_trace::data.linear_reject=1; }
    TraceWarning("LinearAlignment: solver produced NaN/Inf, system is under-constrained");''')
    text=once(text,'  if (std::abs(g.norm() - GRAVITY_VALUE) > 1.0f) {',
      '''  if (init_trace::active()) { init_trace::data.linear_gravity_norm=g.norm(); }
  if (std::abs(g.norm() - GRAVITY_VALUE) > 1.0f) {
    if (init_trace::active()) { init_trace::data.linear_reject=2; }''')
    source=source[:a]+text+source[b:]
    source=once(source,'      TraceWarning("RefineGravity: solver produced NaN/Inf at iter %d, stopping refinement", iter);',
      '''      if (init_trace::active()) { init_trace::data.gravity_refine_nonfinite=1; }
      TraceWarning("RefineGravity: solver produced NaN/Inf at iter %d, stopping refinement", iter);''')
    return prefix(source)
