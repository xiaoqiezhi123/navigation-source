"""Read and summarize passive initialization diagnostics. No device or motion I/O."""
import ctypes

INT_FIELDS = ['abi', 'tracker_id', 'timestamp_ns', 'selector_seen', 'selector_timestamp_ns', 'keyframe_selected', 'keyframe_reason', 'current_tracks', 'last_tracks', 'survivors', 'last_keyframe_ns', 'map_before', 'map_after', 'map_inserted', 'sm_called', 'sm_event', 'sm_keyframe', 'window_before', 'window_after', 'clear_before', 'clear_reason', 'reset_reason', 'evicted', 'oldest_before_ns', 'newest_before_ns', 'oldest_after_ns', 'newest_after_ns', 'span_before_ns', 'span_after_ns', 'keyframe_span_ns', 'required_keyframes', 'required_span_ns', 'max_window_ns', 'reset_timeout_ns', 'gravity_update_ns', 'window_saved', 'window_omitted', 'callback_entered', 'callback_map_count', 'callback_required', 'callback_map_saved', 'callback_map_omitted', 'callback_status', 'basic_status', 'linear_status', 'linear_reject', 'gravity_refine_nonfinite', 'mean_acc_fallback', 'lm_iterations', 'lm_limit', 'lm_stop', 'sba_status', 'sba_iterations', 'sba_limit', 'sba_points', 'sba_observations', 'sba_fixed', 'imu_healthy', 'sba_enabled', 'sba_gpu']
FLOAT_FIELDS = ['survivor_percent', 'survivor_threshold', 'keyframe_max_interval_s', 'imu_frequency', 'expected_samples', 'jitter_samples', 'missing_samples', 'missing_ratio', 'imu_max_gap_ms', 'imu_first_offset_ms', 'imu_last_offset_ms', 'gyro_wall_ms', 'gyro_cpu_ms', 'linear_wall_ms', 'linear_cpu_ms', 'refine_wall_ms', 'refine_cpu_ms', 'basic_wall_ms', 'basic_cpu_ms', 'callback_wall_ms', 'callback_cpu_ms', 'sba_wall_ms', 'sba_cpu_ms', 'update_wall_ms', 'update_cpu_ms', 'lm_initial_cost', 'lm_final_cost', 'linear_gravity_norm', 'sba_initial_cost', 'sba_max_position_delta', 'sba_max_velocity_delta', 'sba_max_acc_bias_delta']
VECTOR_FIELDS = ['basic_velocity', 'basic_gyro_bias', 'basic_acc_bias', 'basic_gravity', 'sba_velocity', 'sba_gyro_bias', 'sba_acc_bias']
CAPACITY = 128

class Keyframe(ctypes.Structure):
    _fields_=[('timestamp_ns',ctypes.c_int64),('sample_count',ctypes.c_int64),('observations',ctypes.c_int64),
              ('preintegration_s',ctypes.c_double),('position',ctypes.c_double*3)]

class InitRecord(ctypes.Structure):
    _fields_=([(name,ctypes.c_int64) for name in INT_FIELDS]
              +[(name,ctypes.c_double) for name in FLOAT_FIELDS]
              +[(name,ctypes.c_double*3) for name in VECTOR_FIELDS]
              +[('window_timestamps',ctypes.c_int64*CAPACITY),('map_keyframes',Keyframe*CAPACITY)])


def read_native(api):
    result=InitRecord()
    if not api.cuvslam_init_diagnostics_read(ctypes.byref(result),ctypes.sizeof(result)):
        raise RuntimeError('初始化详细诊断记录不可用')
    data={name:int(getattr(result,name)) for name in INT_FIELDS}
    data.update({name:float(getattr(result,name)) for name in FLOAT_FIELDS})
    data.update({name:list(getattr(result,name)) for name in VECTOR_FIELDS})
    data['window_timestamps']=list(result.window_timestamps[:result.window_saved])
    data['map_keyframes']=[dict(timestamp_ns=int(k.timestamp_ns),sample_count=int(k.sample_count),
        observations=None if result.callback_status==1 else int(k.observations),preintegration_s=float(k.preintegration_s),
        position=None if result.callback_status==1 else list(k.position))
        for k in result.map_keyframes[:result.callback_map_saved]]
    return data

KEYFRAME_REASONS={-1:'选择器未调用',0:'特征存活率与时间均未触发',1:'首帧',2:'无存活特征',3:'特征存活率低',4:'间隔超时',5:'强制选择',6:'强制不选择'}
CLEAR_REASONS={0:'无',1:'视觉跟踪失败',2:'IMU覆盖不足'}
RESET_REASONS={0:'无',1:'显式重置',2:'首帧无历史',3:'连续失败超时'}

def block_reason(record,data):
    if record.get('state_after')==2:return '正常初始化已完成'
    if data['callback_entered']:
        return {1:'地图关键帧不足',2:'基础求解失败',3:'初始化成功'}.get(data['callback_status'],'回调未完成')
    if data['reset_reason']:return RESET_REASONS[data['reset_reason']]
    if data['clear_reason']:return CLEAR_REASONS[data['clear_reason']]
    if not data['sm_called']:return '本帧未送入初始化状态机（查看保护原因）'
    if data['window_after']<data['required_keyframes']:return '关键帧数量不足'
    if data['span_after_ns']<data['required_span_ns']:return '累计时间不足'
    return '门槛满足，查看回调入口与地图检查'

class InitReporter:
    """Emit all scalar frames, event snapshots and a bounded terminal summary."""
    def __init__(self):
        self.last_summary_ns=0
        self.last_window=None
        self.last_clear='无'
        self.settings=None
        self.counts=dict(selected=0,inserted=0,clears=0,evicted=0,callbacks=0)
        self.done=False
        self.epoch=1

    def process(self,record,data,emit,now_ns):
        if record['state_before']==2 and record['state_after']==2 and not data['callback_entered']:return None
        if self.done and record['state_after']!=2:
            self.done=False;self.epoch+=1;self.last_window=None;self.last_summary_ns=0
            self.counts=dict(selected=0,inserted=0,clears=0,evicted=0,callbacks=0)
            emit('init_restarted',tracker_id=data['tracker_id'],timestamp_ns=data['timestamp_ns'],init_epoch=self.epoch)
        scalar={k:v for k,v in data.items() if k not in ('window_timestamps','map_keyframes')}
        scalar['init_epoch']=self.epoch
        scalar['block_reason']=block_reason(record,data)
        scalar.update(actual_samples=record.get('sample_count'),preintegration_s=record.get('dt_s'),
                      image_interval_ns=record.get('timestamp_ns',data['timestamp_ns'])-record.get('previous_timestamp_ns',data['timestamp_ns']),
                      observations=record.get('observations'),final_pnp_ok=record.get('pnp'),final_success=record.get('success'),
                      guard_mode=record.get('guard_mode'),guard_reason=record.get('guard_reason'),
                      visual_speed=record.get('guard_visual_speed'),visual_omega=record.get('guard_visual_omega'))
        attempted=bool(record.get('visual_attempted','visual_valid' in record))
        visual_ok=record.get('visual_valid') if attempted else None
        reason=record.get('guard_reason')
        scalar['visual_attempted']=attempted
        scalar['visual_ok']=visual_ok
        # Reasons for missing IMU can overwrite the earlier rejection reason.
        # Preserve uncertainty instead of calling a fused failure a visual failure.
        scalar['visual_rejected']=(None if not attempted else True if visual_ok==0 or reason in (1,4)
                                   else False if reason in (0,2,5) else None)
        scalar['fusion_result_rejected']=reason==5 or (reason==2 and visual_ok==1)
        emit('init_frame',**scalar)
        self.counts['selected']+=max(0,data['keyframe_selected'])
        self.counts['inserted']+=data['map_inserted']
        self.counts['clears']+=bool((data['clear_reason'] and data['clear_before']>0) or data['reset_reason'] not in (0,2))
        self.counts['evicted']+=data['evicted']
        self.counts['callbacks']+=data['callback_entered']
        settings=tuple(data[k] for k in ('required_keyframes','required_span_ns','max_window_ns','reset_timeout_ns',
                                        'gravity_update_ns','survivor_threshold','keyframe_max_interval_s','imu_frequency'))
        if data['selector_seen'] and data['required_keyframes'] and settings!=self.settings:
            self.settings=settings
            emit('init_settings',tracker_id=data['tracker_id'],timestamp_ns=data['timestamp_ns'],
                 **dict(zip(('required_keyframes','required_span_ns','max_window_ns','reset_timeout_ns',
                             'gravity_update_ns','survivor_threshold','keyframe_max_interval_s','imu_frequency'),settings)))
        if data['sm_called']:
            previous=self.last_window
            self.last_window=(data['window_after'],data['span_after_ns'],data['keyframe_span_ns'])
            if previous is None or previous[0]!=data['window_after'] or data['clear_reason'] or data['evicted'] or data['reset_reason']:
                emit('init_window',tracker_id=data['tracker_id'],timestamp_ns=data['timestamp_ns'],
                     before=data['window_before'],after=data['window_after'],clear_before=data['clear_before'],
                     clear_reason=CLEAR_REASONS.get(data['clear_reason']),reset_reason=RESET_REASONS.get(data['reset_reason']),
                     evicted=data['evicted'],oldest_before_ns=data['oldest_before_ns'],newest_before_ns=data['newest_before_ns'],
                     span_before_ns=data['span_before_ns'],keyframe_span_ns=data['keyframe_span_ns'],
                     timestamps=data['window_timestamps'],omitted=data['window_omitted'],
                     expected_samples=data['expected_samples'],actual_samples=record['sample_count'],
                     missing_ratio=data['missing_ratio'],imu_max_gap_ms=data['imu_max_gap_ms'])
        if data['clear_reason'] or data['reset_reason'] not in (0,2):
            self.last_clear=(RESET_REASONS.get(data['reset_reason']) if data['reset_reason'] else CLEAR_REASONS.get(data['clear_reason']))
        if data['keyframe_selected'] or data['map_inserted']:
            emit('init_keyframe',tracker_id=data['tracker_id'],timestamp_ns=data['timestamp_ns'],
                 selected=data['keyframe_selected'],reason=KEYFRAME_REASONS.get(data['keyframe_reason']),
                 survivor_percent=data['survivor_percent'],survivors=data['survivors'],
                 current_tracks=data['current_tracks'],last_tracks=data['last_tracks'],
                 last_keyframe_ns=data['last_keyframe_ns'],inserted=data['map_inserted'],
                 sm_called=data['sm_called'],sm_event=data['sm_event'],sm_keyframe=data['sm_keyframe'],
                 map_before=data['map_before'],map_after=data['map_after'],guard_reason=record.get('guard_reason'),
                 visual_valid=record.get('visual_valid'),final_success=record.get('success'))
        if data['callback_entered']:
            emit('init_solve',**scalar,map_keyframe_position_frame='travel_imu_world',map_keyframes=data['map_keyframes'])
        completed=record.get('state_after')==2
        if completed and not self.done:
            self.done=True
            emit('init_completed',tracker_id=data['tracker_id'],timestamp_ns=data['timestamp_ns'],
                 counts=dict(self.counts),sba_status=data['sba_status'],mean_acc_fallback=data['mean_acc_fallback'])
        if completed or now_ns-self.last_summary_ns>=5_000_000_000:
            self.last_summary_ns=now_ns
            window='未知' if self.last_window is None else f'{self.last_window[0]}/{data["required_keyframes"]}，累计{self.last_window[1]/1e9:.2f}s，首末关键帧{self.last_window[2]/1e9:.2f}s'
            if not data['sm_called'] and self.last_window is not None:window+='（上次有效记录）'
            text=f'[IMU初始化] tracker={data["tracker_id"]} {scalar["block_reason"]}；关键帧={window}；最近清空={self.last_clear}'
            if data['callback_entered']:
                basic='未执行' if data['basic_status']<0 else f"{data['basic_wall_ms']:.1f}ms"
                sba='未执行' if data['sba_status']<0 else f"{data['sba_wall_ms']:.1f}ms（成功={data['sba_status']}）"
                text+=f'；基础求解={basic}，SBA={sba}，线性回退={data["mean_acc_fallback"]}'
            return text
        return None
