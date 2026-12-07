// CPU-only integration checks using the production IMU preintegration implementation.
#include "imu_height_native.hpp"
#include "nav_imu_guard.hpp"
#include <cassert>
#include <iostream>

int main(int argc, char**) {
  setenv("CUVSLAM_VISUAL_GUARD","1",1);
  setenv("CUVSLAM_GUARD_MAX_PROPAGATION_S",argc>1?"2":"0",1);
  cuvslam_height_context(3); cuvslam_guard_context(3,1);
  using namespace nav_imu_guard;
  static_assert(sizeof(Record)==128);
  static_assert(sizeof(Bootstrap)==104);
  Pose p; p.info.setIdentity();
  std::optional<Vector3T> g=Vector3T(0,9.81f,0);
  begin(1000000000,966666667,p,g);
  finish(1000000000,p,g,true,true,true,false,true);
  assert(state().ready && state().source==1);
  const auto extrinsic=cuvslam::Isometry3T::Identity();
  Pose v=p;v.w_from_imu.translation().x()=.01f;
  assert(!observe(1033333333,1000000000,p,v,true,extrinsic));
  v.w_from_imu.translation().x()=.5f;
  assert(observe(1066666666,1033333333,p,v,true,extrinsic));
  const Pose saved=state().reference;
  Pose bogus=p;bogus.w_from_imu.translation().x()=999;
  finish(1066666666,bogus,g,true,true,false,true,true);
  assert(state().reference.w_from_imu.translation()==saved.w_from_imu.translation());
  for (int i=0;i<29;++i) {
    assert(observe(1099999999+33333333LL*i,1066666666+33333333LL*i,p,v,true,extrinsic));
  }
  assert(!observe(1099999999+33333333LL*29,1066666666+33333333LL*29,p,v,true,extrinsic));
  assert(!accept_solution(p,bogus,33333333,true));
  v=p;v.w_from_imu.translation().x()=.01f;
  assert(accept_solution(p,v,33333333,true));
  // Pure rotation must also reject independently of position magnitude.
  state().visual_time=1000000000;state().visual_pose=extrinsic;
  v=p;v.w_from_imu.linear()=Eigen::AngleAxisf(.2f,Vector3T::UnitY()).toRotationMatrix();
  assert(observe(1033333333,1000000000,p,v,true,extrinsic));
  assert(state().out.visual_omega>2.5 && state().out.visual_speed==0);

  Bootstrap b{};b.abi=1;b.tracker_id=3;b.request_id=123;b.source=3;b.gravity_body[1]=9.81;
  assert(cuvslam_guard_bootstrap(&b,sizeof(b))==1);
  p.w_from_imu.translation().x()=3;p.velocity=Vector3T(4,5,6);
  assert(begin(1100000000,1066666666,p,g));
  assert(p.velocity.isZero() && p.w_from_imu.translation().x()==3);
  assert(state().last_bootstrap_id==123);
  p.velocity=Vector3T(1,2,3);
  assert(cuvslam_guard_bootstrap(&b,sizeof(b))==1);
  assert(!begin(1133333333,1100000000,p,g));
  assert(p.velocity==Vector3T(1,2,3));
  b.request_id=124;b.gravity_body[1]=0;
  assert(cuvslam_guard_bootstrap(&b,sizeof(b))==0);
  assert(state().last_bootstrap_id==123);

  cuvslam_guard_context(5,1);
  assert(!state().ready);
  cuvslam_guard_context(3,1);
  p=Pose{};p.info.setIdentity();
  state().reference=p;state().reference_time=1000000000;state().gravity=Vector3T(0,9.81f,0);state().ready=true;
  cuvslam::imu::ImuCalibration calibration;
  cuvslam::imu::ImuMeasurementStorage storage(1000);
  for (int i=1;i<=20;++i) {
    storage.push_back({1000000000+5000000LL*i,Vector3T(0,-9.81f,0),Vector3T::Zero()});
  }
  Pose predicted;
  assert(propagate(1100000000,calibration,storage,predicted));
  assert(predicted.w_from_imu.translation().norm()<1e-5 && predicted.velocity.norm()<1e-5);
  if (argc>1) {
    begin(4000000000,1100000000,p,g);
    assert(!propagate(4000000000,calibration,storage,predicted));
    assert(!state().ready && state().out.reason==6);
    finish(4000000000,p,g,true,false,false,false,false);
    assert(!state().out.imu_ready);
    need_bootstrap();
    assert(cuvslam_guard_preserve_state(4000000000));
    assert(!cuvslam_guard_preserve_state(4000000001));
  } else {
    // Five seconds, with a buffer holding only 200ms: incremental propagation
    // must preserve constant velocity even when the initial samples are evicted.
    state()=State{};
    p=Pose{}; p.info.setIdentity(); p.velocity=Vector3T(.5f,0,0);
    state().reference=p; state().reference_time=1000000000;
    state().gravity=*g; state().ready=true;
    cuvslam::imu::ImuMeasurementStorage rolling(40);
    for (int i=1;i<=1000;++i) {
      const int64_t ts=1000000000+5000000LL*i;
      rolling.push_back({ts,Vector3T(0,-9.81f,0),Vector3T::Zero()});
      if (i%5==0) {
        assert(propagate(ts,calibration,rolling,predicted));
        assert(std::abs(predicted.w_from_imu.translation().x()-.5f*i*.005f)<.001f);
        assert(state().out.reason!=6);
      }
    }
    assert(std::abs(state().out.propagation_s-5.)<1e-9);
    assert(std::abs(predicted.info(0,0)-1.f/2501.f)<1e-8);
    assert(std::abs(imu_height_diag::record.fallback_dt_s-.025)<1e-6);
    // A valid fused solution resets the cumulative interval and debounce state.
    state().rejected=false;
    finish(6000000000,predicted,g,true,true,true,false,true);
    assert(state().reference_time==6000000000 && state().propagation_time==-1);

    // Incremental integration must agree with a full integration under changing
    // orientation and acceleration, including nonzero sensor bias.
    state()=State{};p=Pose{};p.info.setIdentity();p.velocity=Vector3T(.1f,0,0);
    p.gyro_bias=Vector3T(.01f,.02f,.03f);p.acc_bias=Vector3T(.01f,.02f,.03f);
    state().reference=p;state().reference_time=1000000000;state().gravity=*g;state().ready=true;
    cuvslam::imu::ImuMeasurementStorage whole(1000),small(40);
    for (int i=1;i<=800;++i) {
      const int64_t ts=1000000000+5000000LL*i;
      cuvslam::imu::ImuMeasurement m{ts,Vector3T(.1f,-9.81f,0)+p.acc_bias,Vector3T(0,.3f,0)+p.gyro_bias};
      whole.push_back(m);small.push_back(m);
      if (i%5==0) {
        assert(propagate(ts,calibration,small,predicted));
      }
    }
    cuvslam::sba_imu::IMUPreintegration full(calibration,whole,p.gyro_bias,p.acc_bias,1000000001,5000000000);
    Pose expected;p.predict_pose(*g,full,expected);
    assert((expected.w_from_imu.translation()-predicted.w_from_imu.translation()).norm()<.002f);
    assert((expected.velocity-predicted.velocity).norm()<.002f);
    assert((expected.w_from_imu.linear()-predicted.w_from_imu.linear()).norm()<.002f);

    // Test both motion metrics through real preintegration, not mocked output.
    for (int fault: {7,8}) {
      state()=State{}; p=Pose{};p.info.setIdentity();
      p.velocity=fault==7?Vector3T(3,0,0):Vector3T::Zero();
      state().reference=p; state().reference_time=1000000000;
      state().gravity=*g;state().ready=true;
      cuvslam::imu::ImuMeasurementStorage fast(100);
      bool rejected=false;
      for (int i=1;i<=60;++i) {
        const int64_t ts=1000000000+5000000LL*i;
        fast.push_back({ts,Vector3T(0,-9.81f,0),fault==8?Vector3T(0,3,0):Vector3T::Zero()});
        if (i%5==0) {
          if (!propagate(ts,calibration,fast,predicted)) {
            assert(ts>=1225000000);rejected=true;break;
          }
          assert(ts<1250000000);
        }
      }
      assert(rejected && !state().ready && state().out.reason==fault);
      need_bootstrap();assert(state().out.reason==fault);
      begin(1400000000,1375000000,p,g);
      assert(state().out.imu_exceed_s>=.2);
      assert(fault==7?state().out.imu_speed>2.5:state().out.imu_omega>2.5);
      assert(observe(1400000000,1375000000,p,p,true,extrinsic));
      assert(!accept_solution(p,p,25000000,true));
      finish(1400000000,p,g,true,true,true,false,true);
      assert(!state().ready && state().out.reason==fault);
      // A one-shot stopped bootstrap explicitly clears the latched fault.
      b.request_id+=1;b.gravity_body[1]=9.81;
      assert(cuvslam_guard_bootstrap(&b,sizeof(b))==1);
      assert(begin(1425000000,1400000000,p,g));
      assert(state().ready && state().motion_fault==0 && state().speed_exceed_since==-1);
    }
    // A brief spike, and speed/omega alternating, cannot combine into one fault.
    state()=State{};p=Pose{};p.info.setIdentity();state().ready=true;
    p.velocity=Vector3T(3,0,0);assert(propagation_motion_ok(1000000000,p,0));
    assert(propagation_motion_ok(1100000000,p,0));
    p.velocity.setZero();assert(propagation_motion_ok(1150000000,p,0));
    assert(propagation_motion_ok(1200000000,p,3));
    assert(state().speed_exceed_since==-1 && state().omega_exceed_since==1200000000);
    assert(propagation_motion_ok(1300000000,p,0));
    assert(state().omega_exceed_since==-1);
    // Per-frame vector average, with the reference gyro bias removed.
    state()=State{};p=Pose{};p.info.setIdentity();p.gyro_bias=Vector3T(0,1,0);
    state().reference=p;state().reference_time=1000000000;state().gravity=*g;state().ready=true;
    cuvslam::imu::ImuMeasurementStorage spike(100);
    for (int i=1;i<=5;++i) {
      spike.push_back({1000000000+5000000LL*i,Vector3T(0,-9.81f,0),Vector3T(0,i==1?11.f:1.f,0)});
    }
    assert(propagate(1025000000,calibration,spike,predicted));
    assert(std::abs(state().out.imu_omega-2.)<1e-5 && state().omega_exceed_since==-1);
    // No data, future-only data, nonfinite data and backward timestamps fail as
    // data errors rather than being presented as stationary motion.
    for (int bad: {0,1,2,3}) {
      state()=State{};p=Pose{};p.info.setIdentity();
      state().reference=p;state().reference_time=1000000000;state().gravity=*g;state().ready=true;
      cuvslam::imu::ImuMeasurementStorage invalid(10);
      if (bad==1) { invalid.push_back({1100000000,Vector3T::Zero(),Vector3T::Zero()}); }
      if (bad==2) { invalid.push_back({1005000000,Vector3T::Zero(),Vector3T(NAN,0,0)}); }
      assert(!propagate(bad==3?999999999:1025000000,calibration,invalid,predicted));
      assert(!state().ready && state().out.reason==9);
    }
  }
  // A genuine tracker reset cannot retain a previous calibrated snapshot.
  reset();
  assert(!state().ready && state().reference_time==-1 && state().source==0);
  assert(!cuvslam_guard_preserve_state(4000000000));
  std::cout << "native guard: jump rejection, 30-frame recovery, bounded-buffer unlimited propagation, motion debounce, data validity, state isolation: OK\n";
}
