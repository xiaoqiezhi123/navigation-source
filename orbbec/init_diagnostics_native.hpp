// Passive initialization telemetry, shared across private instrumented TUs.
#pragma once
#include <algorithm>
#include <cmath>
#include <ctime>

namespace init_trace {
constexpr int kCapacity=128;
struct Keyframe {
  int64_t timestamp_ns, sample_count, observations;
  double preintegration_s, position[3];
};
struct Record {
  int64_t abi;
  int64_t tracker_id;
  int64_t timestamp_ns;
  int64_t selector_seen;
  int64_t selector_timestamp_ns;
  int64_t keyframe_selected;
  int64_t keyframe_reason;
  int64_t current_tracks;
  int64_t last_tracks;
  int64_t survivors;
  int64_t last_keyframe_ns;
  int64_t map_before;
  int64_t map_after;
  int64_t map_inserted;
  int64_t sm_called;
  int64_t sm_event;
  int64_t sm_keyframe;
  int64_t window_before;
  int64_t window_after;
  int64_t clear_before;
  int64_t clear_reason;
  int64_t reset_reason;
  int64_t evicted;
  int64_t oldest_before_ns;
  int64_t newest_before_ns;
  int64_t oldest_after_ns;
  int64_t newest_after_ns;
  int64_t span_before_ns;
  int64_t span_after_ns;
  int64_t keyframe_span_ns;
  int64_t required_keyframes;
  int64_t required_span_ns;
  int64_t max_window_ns;
  int64_t reset_timeout_ns;
  int64_t gravity_update_ns;
  int64_t window_saved;
  int64_t window_omitted;
  int64_t callback_entered;
  int64_t callback_map_count;
  int64_t callback_required;
  int64_t callback_map_saved;
  int64_t callback_map_omitted;
  int64_t callback_status;
  int64_t basic_status;
  int64_t linear_status;
  int64_t linear_reject;
  int64_t gravity_refine_nonfinite;
  int64_t mean_acc_fallback;
  int64_t lm_iterations;
  int64_t lm_limit;
  int64_t lm_stop;
  int64_t sba_status;
  int64_t sba_iterations;
  int64_t sba_limit;
  int64_t sba_points;
  int64_t sba_observations;
  int64_t sba_fixed;
  int64_t imu_healthy, sba_enabled, sba_gpu;
  double survivor_percent;
  double survivor_threshold;
  double keyframe_max_interval_s;
  double imu_frequency;
  double expected_samples;
  double jitter_samples;
  double missing_samples;
  double missing_ratio;
  double imu_max_gap_ms;
  double imu_first_offset_ms;
  double imu_last_offset_ms;
  double gyro_wall_ms;
  double gyro_cpu_ms;
  double linear_wall_ms;
  double linear_cpu_ms;
  double refine_wall_ms;
  double refine_cpu_ms;
  double basic_wall_ms;
  double basic_cpu_ms;
  double callback_wall_ms;
  double callback_cpu_ms;
  double sba_wall_ms;
  double sba_cpu_ms;
  double update_wall_ms;
  double update_cpu_ms;
  double lm_initial_cost;
  double lm_final_cost;
  double linear_gravity_norm;
  double sba_initial_cost;
  double sba_max_position_delta;
  double sba_max_velocity_delta;
  double sba_max_acc_bias_delta;
  double basic_velocity[3];
  double basic_gyro_bias[3];
  double basic_acc_bias[3];
  double basic_gravity[3];
  double sba_velocity[3];
  double sba_gyro_bias[3];
  double sba_acc_bias[3];
  int64_t window_timestamps[kCapacity];
  Keyframe map_keyframes[kCapacity];
};
inline thread_local Record data{};
inline bool active() { return imu_height_diag::active; }
inline void context(int64_t tracker) {
  data={};data.abi=1;data.tracker_id=tracker;data.timestamp_ns=-1;
  data.keyframe_reason=-1;data.keyframe_selected=0;
  data.basic_status=data.linear_status=data.sba_status=-1;
  data.survivor_percent=-1;data.lm_initial_cost=data.lm_final_cost=-1;
  data.sba_initial_cost=-1;data.linear_gravity_norm=-1;
}
inline double cpu_ms() {
  timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
  return t.tv_sec*1000.+t.tv_nsec*1e-6;
}
struct Timer {
  double *wall, *cpu, started=0, cpu_started=0;
  Timer(double& w,double& c):wall(active()?&w:nullptr),cpu(active()?&c:nullptr) {
    if (wall) { started=imu_height_diag::clock_ms();cpu_started=cpu_ms(); }
  }
  ~Timer() { if (wall) { *wall+=imu_height_diag::clock_ms()-started;*cpu+=cpu_ms()-cpu_started; } }
};
template<class S> inline void settings(const S& s) {
  if (!active()) { return; }
  data.required_keyframes=s.min_num_kf_for_gravity;data.required_span_ns=s.min_time_period_ns;
  data.max_window_ns=s.max_time_period_ns;data.reset_timeout_ns=s.max_integration_time_ns;
  data.gravity_update_ns=s.gravity_update_period_ns;
}
template<class L> inline void window(const L& timeline,int64_t timestamp,bool before) {
  if (!active()) { return; }
  const int64_t n=timeline.size();
  const int64_t oldest=n?timeline.front():-1,newest=n?timeline.back():-1;
  if (before) {
    data.window_before=n;data.oldest_before_ns=oldest;data.newest_before_ns=newest;
    data.span_before_ns=n?timestamp-oldest:0;
  } else {
    data.window_after=n;data.oldest_after_ns=oldest;data.newest_after_ns=newest;
    data.span_after_ns=n?timestamp-oldest:0;data.keyframe_span_ns=n?newest-oldest:0;
    data.window_saved=std::min<int64_t>(n,kCapacity);data.window_omitted=n-data.window_saved;
    int i=0;for (const auto ts:timeline) { if (i>=data.window_saved) { break; } data.window_timestamps[i++]=ts; }
  }
}
template<class P> inline void pose(const P& p,bool basic) {
  if (!active()) { return; }
  imu_height_diag::vec(basic?data.basic_velocity:data.sba_velocity,p.velocity);
  imu_height_diag::vec(basic?data.basic_gyro_bias:data.sba_gyro_bias,p.gyro_bias);
  imu_height_diag::vec(basic?data.basic_acc_bias:data.sba_acc_bias,p.acc_bias);
}
} // namespace init_trace

#ifndef IMU_HEIGHT_NO_EXPORTS
extern "C" {
__attribute__((visibility("default"))) int cuvslam_init_diagnostics_size() { return sizeof(init_trace::Record); }
__attribute__((visibility("default"))) int cuvslam_init_diagnostics_read(void* out,int capacity) {
  if (capacity!=sizeof(init_trace::Record) || init_trace::data.abi!=1) { return 0; }
  std::memcpy(out,&init_trace::data,sizeof(init_trace::Record));return 1;
}
}
#endif
