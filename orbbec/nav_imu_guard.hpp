// Navigation-only extension, compiled into the private tracker translation unit.
#pragma once
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <limits>
#include <unordered_map>
#include "imu/imu_sba_problem.h"

namespace nav_imu_guard {
using cuvslam::Matrix3T;
using cuvslam::Matrix15T;
using cuvslam::Vector3T;
using cuvslam::sba_imu::Pose;

struct Record {
  int64_t abi, tracker_id, timestamp_ns, mode, imu_ready, source, reason;
  int64_t recovery_count, bootstrap_token, reference_timestamp_ns;
  double visual_speed, visual_omega, propagation_s;
  double imu_speed, imu_omega, imu_exceed_s;
};
struct Bootstrap {
  int64_t abi, tracker_id, request_id, source;
  double gyro_bias[3], acc_bias[3], gravity_body[3];
};
struct State {
  Record out{};
  Bootstrap request{};
  Pose reference;
  Vector3T gravity = Vector3T::Zero();
  int64_t reference_time = -1, visual_time = -1;
  int64_t last_bootstrap_id = 0;
  cuvslam::Isometry3T visual_pose = cuvslam::Isometry3T::Identity();
  bool ready = false, protecting = false, rejected = false, bootstrap_applied = false;
  bool candidate_seen = false, candidate_ok = false;
  int source = 0, recovery = 0, motion_fault = 0;
  Pose propagated;
  int64_t propagation_time = -1, speed_exceed_since = -1, omega_exceed_since = -1;
};
inline thread_local int64_t tracker_id = -1;
inline thread_local bool travel = false;
inline thread_local std::unordered_map<int64_t, State> states;

inline bool enabled() {
  static const bool on = [] { const char* v=std::getenv("CUVSLAM_VISUAL_GUARD"); return v && std::strcmp(v,"1")==0; }();
  return on && travel && tracker_id >= 0;
}
inline State& state() { return states[tracker_id]; }
inline double setting(const char* name, double fallback) {
  const char* value=std::getenv(name);
  if (!value) { return fallback; }
  char* end=nullptr; const double result=std::strtod(value,&end);
  return end && *end=='\0' && std::isfinite(result) && result>0 ? result : fallback;
}
inline double entry_v() { static const double v=setting("CUVSLAM_GUARD_ENTRY_V",2.); return v; }
inline double entry_w() { static const double v=setting("CUVSLAM_GUARD_ENTRY_W",2.5); return v; }
inline double exit_v() { static const double v=setting("CUVSLAM_GUARD_EXIT_V",1.5); return v; }
inline double exit_w() { static const double v=setting("CUVSLAM_GUARD_EXIT_W",2.); return v; }
inline int recovery_frames() { static const int n=static_cast<int>(setting("CUVSLAM_GUARD_RECOVERY_FRAMES",30)); return n; }
inline double max_propagation() {
  static const double t=[] {
    const char* value=std::getenv("CUVSLAM_GUARD_MAX_PROPAGATION_S");
    if (!value) { return 2.; }
    char* end=nullptr; const double result=std::strtod(value,&end);
    return end!=value && *end=='\0' && std::isfinite(result) && result>=0 ? result : 2.;
  }();
  return t;
}
inline double imu_max_speed() { static const double v=setting("CUVSLAM_GUARD_IMU_MAX_SPEED",2.5); return v; }
inline double imu_max_omega() { static const double w=setting("CUVSLAM_GUARD_IMU_MAX_OMEGA",2.5); return w; }
inline double imu_exceed_duration() { static const double t=setting("CUVSLAM_GUARD_IMU_EXCEED_DURATION",.2); return t; }
inline void clear_propagation() {
  auto& s=state(); s.propagation_time=-1; s.speed_exceed_since=s.omega_exceed_since=-1;
}
inline double angle(const Matrix3T& a, const Matrix3T& b) {
  return std::acos(std::clamp((static_cast<double>((a.transpose()*b).trace())-1.)*.5,-1.,1.));
}
inline bool valid(const Pose& p) {
  return p.w_from_imu.matrix().allFinite() && p.velocity.allFinite() &&
         p.gyro_bias.allFinite() && p.acc_bias.allFinite() && p.info.allFinite();
}
inline void reason(int value) { state().out.reason=value; }

// Called once on the tracker thread, before any solve can mutate state.
inline bool begin(int64_t timestamp, int64_t previous, Pose& pose, std::optional<Vector3T>& gravity) {
  auto& s=state();
  const Record previous_out=s.out;
  s.out={}; s.out.abi=1; s.out.tracker_id=tracker_id; s.out.timestamp_ns=timestamp;
  s.out.visual_speed=s.out.visual_omega=std::numeric_limits<double>::quiet_NaN();
  s.out.imu_speed=s.out.imu_omega=std::numeric_limits<double>::quiet_NaN();
  s.out.reason=s.motion_fault;
  if (s.motion_fault) {
    s.out.imu_speed=previous_out.imu_speed; s.out.imu_omega=previous_out.imu_omega;
    s.out.imu_exceed_s=previous_out.imu_exceed_s; s.out.propagation_s=previous_out.propagation_s;
  }
  s.out.bootstrap_token=s.last_bootstrap_id;
  s.rejected=false; s.candidate_seen=false; s.candidate_ok=false; s.bootstrap_applied=false;
  if (!enabled()) { return false; }
  const auto& b=s.request;
  if (b.abi==1 && b.request_id>0 && b.request_id!=s.last_bootstrap_id && b.source>=2 && b.source<=3) {
    const Vector3T bg(b.gyro_bias[0],b.gyro_bias[1],b.gyro_bias[2]);
    const Vector3T ba(b.acc_bias[0],b.acc_bias[1],b.acc_bias[2]);
    const Vector3T gb(b.gravity_body[0],b.gravity_body[1],b.gravity_body[2]);
    if (bg.allFinite() && ba.allFinite() && gb.allFinite() && bg.norm()<.5f && ba.norm()<3.f &&
        gb.norm()>8.f && gb.norm()<12.f) {
      pose.gyro_bias=bg; pose.acc_bias=ba; pose.velocity.setZero();
      pose.info.setZero();
      pose.info.diagonal().segment<3>(0).setConstant(1e3f);
      pose.info.diagonal().segment<3>(3).setConstant(1e4f);
      pose.info.diagonal().segment<3>(6).setConstant(1e3f);
      pose.info.diagonal().segment<3>(9).setConstant(1e4f);
      pose.info.diagonal().segment<3>(12).setConstant(1.f); // Accelerometer bias is a prior, not a static calibration.
      gravity=pose.w_from_imu.linear()*gb;
      s.reference=pose; s.reference_time=previous>=0?previous:timestamp;
      s.gravity=*gravity; s.ready=true; s.source=static_cast<int>(b.source);
      s.motion_fault=0; s.out.reason=0; clear_propagation();
      s.protecting=true; s.recovery=0; s.bootstrap_applied=true;
      s.last_bootstrap_id=b.request_id; s.out.bootstrap_token=b.request_id;
      s.request.abi=0; // one-shot request; replaying a request cannot repeatedly zero velocity.
    }
  }
  return s.bootstrap_applied;
}

inline bool observe(int64_t timestamp, int64_t previous_time, const Pose& previous,
                    const Pose& candidate, bool ok, const cuvslam::Isometry3T& imu_from_rig) {
  auto& s=state(); s.candidate_seen=true; s.candidate_ok=ok;
  if (!enabled()) { return false; }
  if (s.motion_fault) {
    s.protecting=true; s.rejected=true; s.out.reason=s.motion_fault; return true;
  }
  bool bad=!ok || !valid(candidate);
  if (!bad) {
    const auto current=candidate.w_from_imu*imu_from_rig;
    const auto prior=s.visual_time>=0?s.visual_pose:previous.w_from_imu*imu_from_rig;
    const int64_t old=s.visual_time>=0?s.visual_time:previous_time;
    const double dt=(timestamp-old)*1e-9;
    if (old>=0 && dt>0 && dt<.5) {
      s.out.visual_speed=(current.translation()-prior.translation()).norm()/dt;
      s.out.visual_omega=angle(prior.linear(),current.linear())/dt;
      bad=s.out.visual_speed>entry_v() || s.out.visual_omega>entry_w();
    } else if (old>=0) { bad=true; }
    s.visual_pose=current; s.visual_time=timestamp;
  }
  if (bad) {
    s.protecting=true; s.recovery=0; s.out.reason=ok?1:2;
  } else if (s.protecting) {
    if (s.out.visual_speed<exit_v() && s.out.visual_omega<exit_w()) { ++s.recovery; }
    else { s.recovery=0; }
    s.out.reason=4;
  }
  s.rejected=bad || (s.protecting && s.recovery<recovery_frames());
  return s.rejected;
}

inline bool accept_solution(const Pose& before, const Pose& candidate, int64_t dt_ns, bool ok) {
  auto& s=state();
  if (!enabled()) { return ok; }
  if (s.motion_fault) { s.out.reason=s.motion_fault; return false; }
  const double dt=dt_ns*1e-9;
  const bool sane=ok && valid(candidate) && dt>0 &&
      (candidate.w_from_imu.translation()-before.w_from_imu.translation()).norm()/dt<=entry_v() &&
      angle(before.w_from_imu.linear(),candidate.w_from_imu.linear())/dt<=entry_w();
  if (!sane) {
    s.protecting=true; s.rejected=true; s.recovery=0; s.out.reason=ok?5:2;
  } else {
    s.protecting=false; s.rejected=false; s.recovery=0; s.out.reason=0;
  }
  return sane;
}

// Motion faults stay latched until explicit stopped bootstrap or tracker reset.
inline bool propagation_motion_ok(int64_t timestamp, const Pose& output, double omega) {
  auto& s=state();
  s.out.imu_speed=output.velocity.norm(); s.out.imu_omega=omega;
  const bool speed_bad=s.out.imu_speed>imu_max_speed();
  const bool omega_bad=omega>imu_max_omega();
  if (speed_bad) {
    if (s.speed_exceed_since<0) { s.speed_exceed_since=timestamp; }
  } else { s.speed_exceed_since=-1; }
  if (omega_bad) {
    if (s.omega_exceed_since<0) { s.omega_exceed_since=timestamp; }
  } else { s.omega_exceed_since=-1; }
  const double speed_s=s.speed_exceed_since<0?0.:(timestamp-s.speed_exceed_since)*1e-9;
  const double omega_s=s.omega_exceed_since<0?0.:(timestamp-s.omega_exceed_since)*1e-9;
  s.out.imu_exceed_s=std::max(speed_s,omega_s);
  if ((speed_bad && speed_s>=imu_exceed_duration()) || (omega_bad && omega_s>=imu_exceed_duration())) {
    s.motion_fault=speed_bad && speed_s>=imu_exceed_duration()?7:8;
    s.out.reason=s.motion_fault; s.ready=false; s.rejected=true; s.protecting=true;
    return false;
  }
  return true;
}

template<class Calibration, class Storage>
inline bool propagate(int64_t timestamp, const Calibration& calibration, const Storage& storage, Pose& output) {
  auto& s=state();
  if (!enabled() || !s.ready || s.reference_time<0) { return false; }
  const int64_t from=s.propagation_time>=0?s.propagation_time:s.reference_time;
  const auto invalid=[&]() { s.out.reason=9; s.ready=false; return false; };
  if (timestamp<=from) { return invalid(); }
  const double elapsed=(timestamp-s.reference_time)*1e-9;
  s.out.propagation_s=elapsed;
  if (max_propagation()>0 && elapsed>max_propagation()) {
    s.out.reason=6; s.ready=false; return false;
  }
  const Pose& base=s.propagation_time>=0?s.propagated:s.reference;
  // Exclusive lower bound avoids counting the previous frame's boundary sample twice.
  if (!std::isfinite(calibration.frequency()) || calibration.frequency()<=0) { return invalid(); }
  cuvslam::sba_imu::IMUPreintegration preint(base.gyro_bias,base.acc_bias);
  Vector3T mean_gyro=Vector3T::Zero();
  int64_t previous=from;
  bool samples_valid=true;
  storage.iterate_from_to(from+1,timestamp,[&](const cuvslam::imu::ImuMeasurement& sample) {
    if (!samples_valid) { return; }
    if (sample.time_ns<=previous || sample.time_ns>timestamp ||
        !sample.angular_velocity.allFinite() || !sample.linear_acceleration.allFinite()) {
      samples_valid=false; return;
    }
    mean_gyro+=sample.angular_velocity-base.gyro_bias;
    preint.IntegrateNewMeasurement(calibration,sample);
    previous=sample.time_ns;
  });
  if (!samples_valid || preint.empty()) { return invalid(); }
  mean_gyro/=static_cast<float>(preint.size());
  if (!base.predict_pose(s.gravity,preint,output) || !valid(output) || !mean_gyro.allFinite()) { return invalid(); }
  if (!propagation_motion_ok(timestamp,output,mean_gyro.norm())) { return false; }
  // Discount from the last accepted fused prior, rather than repeatedly discounting
  // each incremental state. This is a heuristic prior, not propagated covariance.
  output.info=s.reference.info/static_cast<float>(1.+100.*elapsed*elapsed);
  imu_height_diag::fallback(output,Pose{base.w_from_imu,base.velocity,
                                      base.gyro_bias,base.acc_bias,preint,base.info});
  s.propagated=output; s.propagation_time=timestamp;
  return true;
}

inline bool use_imu() { return enabled() && state().ready; }
inline bool suppress_updates() { return enabled() && state().rejected; }
inline void reset() {
  if (!enabled()) { return; }
  const Record previous=state().out;
  state()=State{};
  state().out=previous;
  state().out.mode=3; state().out.imu_ready=0; state().out.source=0; state().out.reason=3;
}
inline void need_bootstrap() {
  auto& s=state(); s.ready=false; s.protecting=true; s.rejected=true;
  if (s.out.reason<6 || s.out.reason>9) { s.out.reason=3; }
}
inline void finish(int64_t timestamp, const Pose& pose, const std::optional<Vector3T>& gravity,
                   bool native_initialized, bool imu_healthy, bool pnp_ok, bool integrated, bool success) {
  auto& s=state();
  if (!enabled()) { return; }
  if (!imu_healthy) { s.ready=false; }
  if (!s.motion_fault && success && pnp_ok && !s.rejected && imu_healthy && gravity && valid(pose) &&
      pose.velocity.norm()<=entry_v()*1.5 && pose.gyro_bias.norm()<.5f && pose.acc_bias.norm()<3.f &&
      (native_initialized || s.source>=2)) {
    s.reference=pose; s.reference_time=timestamp; s.gravity=*gravity; s.ready=true;
    clear_propagation();
    if (native_initialized && (s.source==0 || imu_height_diag::record.init_success==1)) { s.source=1; }
  }
  s.out.mode=!s.ready?3:(integrated?2:1);
  if (!s.ready && !s.rejected && !native_initialized && s.source==0) { s.out.mode=0; }
  s.out.imu_ready=s.ready; s.out.source=s.source; s.out.recovery_count=s.recovery;
  s.out.reference_timestamp_ns=s.reference_time;
}
} // namespace nav_imu_guard

extern "C" {
// A rejected frame with no usable IMU still returns failure. Preserve its map
// and IMU buffer while the scheduler stops and prepares a replacement state.
__attribute__((visibility("default"))) int cuvslam_guard_preserve_state(int64_t timestamp) {
  return nav_imu_guard::enabled() && nav_imu_guard::state().rejected &&
         nav_imu_guard::state().out.timestamp_ns==timestamp && nav_imu_guard::state().out.mode==3;
}
__attribute__((visibility("default"))) void cuvslam_guard_context(int64_t id, int travel) {
  nav_imu_guard::tracker_id=id; nav_imu_guard::travel=travel!=0;
}
__attribute__((visibility("default"))) int cuvslam_guard_record_size() { return sizeof(nav_imu_guard::Record); }
__attribute__((visibility("default"))) int cuvslam_guard_read(void* out, int capacity) {
  if (capacity!=sizeof(nav_imu_guard::Record)) { return 0; }
  std::memcpy(out,&nav_imu_guard::state().out,sizeof(nav_imu_guard::Record)); return 1;
}
__attribute__((visibility("default"))) int cuvslam_guard_bootstrap(const void* data, int capacity) {
  if (!nav_imu_guard::enabled() || capacity!=sizeof(nav_imu_guard::Bootstrap)) { return 0; }
  nav_imu_guard::Bootstrap request; std::memcpy(&request,data,sizeof(request));
  if (request.abi!=1 || request.tracker_id!=nav_imu_guard::tracker_id || request.request_id<=0 || request.source<2 || request.source>3) { return 0; }
  double bg=0,ba=0,g=0;
  for (int i=0;i<3;++i) {
    if (!std::isfinite(request.gyro_bias[i]) || !std::isfinite(request.acc_bias[i]) || !std::isfinite(request.gravity_body[i])) { return 0; }
    bg+=request.gyro_bias[i]*request.gyro_bias[i];ba+=request.acc_bias[i]*request.acc_bias[i];g+=request.gravity_body[i]*request.gravity_body[i];
  }
  if (bg>=.25 || ba>=9. || g<=64. || g>=144.) { return 0; }
  auto& state=nav_imu_guard::state();
  if (request.request_id==state.last_bootstrap_id) { return 1; }
  state.request=request; return 1;
}
}
