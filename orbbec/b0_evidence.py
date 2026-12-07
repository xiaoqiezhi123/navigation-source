"""Read-only evidence progress in the supervisor, outside the camera hot path."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

PARTS = ('odom_track', 'odom_get_state', 'slam_track', 'slam_get_pose')


class Evidence:
    def __init__(self, directory, mode, printer=print):
        self.directory = Path(directory)
        self.mode = mode
        self.printer = printer
        self.offsets = {}
        keys = ('native_parts','slow_60','slow_500','mutex_wait','mutex_hold',
                'condition_wait','camera_drop','stage_timeout','capture_begin',
                'gpu_details','stack_with_frames','stack_failed','capture_timeout','capture_cancelled')
        self.counts = Counter(dict.fromkeys(keys,0))
        self.parts = Counter()
        self.max_wall = {}
        self.notified = set()
        self.native_ready = False
        self.issues = set()
        self.last_progress = time.monotonic()

    def say(self, message):
        with (self.directory/'证据提示.log').open('a') as log:
            log.write(message+'\n')
        try:
            self.printer(message)
        except (BrokenPipeError, OSError):
            pass

    def once(self, key, message):
        if key not in self.notified:
            self.notified.add(key)
            self.say(message)

    def observe(self, path, event):
        kind = event.get('kind')
        if kind == 'probe_ready':
            if event.get('native_enabled'):
                self.native_ready = True
                self.once(('ready',path.name), '[证据] native 探针已就绪：墙钟/CPU 双计时、锁/CUDA 监测已启用。')
            else:
                self.issues.add('native 探针未启用')
                self.once(('disabled',path.name), '[证据] native 探针未启用，本轮不能作为完整诊断。')
        if kind == 'native_phase':
            phase = event.get('phase')
            if phase not in PARTS:
                return
            self.parts[phase] += 1
            self.counts['native_parts'] += 1
            wall = event.get('wall_ms',0)
            self.max_wall[phase] = max(self.max_wall.get(phase,0),wall)
            if set(self.parts) == set(PARTS):
                self.once('four_parts', '[证据] tracker 四步 native 墙钟/CPU 计时均已收到。')
            if wall >= 60:
                self.counts['slow_60'] += 1
            if wall >= 500:
                self.counts['slow_500'] += 1
                self.once(('slow',phase), f"[证据] 已记录长耗时：{phase} 墙钟={wall:.1f}ms CPU={event.get('cpu_ms',0):.1f}ms；已落盘，需结合明细判因。")
        elif kind in ('mutex_wait','mutex_hold','condition_wait','camera_drop','stage_timeout','capture_begin'):
            self.counts[kind] += 1
        elif kind and kind.startswith(('cuda_','driver_')):
            self.counts['gpu_details'] += 1
        elif kind == 'capture_end':
            success = event.get('returncode') == 0 and event.get('has_frames') is True
            self.counts['stack_with_frames' if success else 'stack_failed'] += 1
            if success:
                self.say('[证据] 抓栈成功：正常退出且有 #0 栈帧；是否命中阻塞点仍需结合计时分析。')
            else:
                self.say('[证据] 抓栈未得到有效结果：检查本轮 stacks.log；不要按采集成功结束判断。')
        elif kind in ('capture_timeout','capture_cancelled'):
            self.counts[kind] += 1
            self.say(f'[证据] 抓栈{"超时" if kind=="capture_timeout" else "取消"}，原始记录已保留。')
        elif kind in ('coverage_loss','coverage_final'):
            if any(event.get(key,0) for key in ('ring_lost','lock_table_overflow','writer_drops')):
                self.issues.add('native 记录存在覆盖丢失/溢出')
                self.once('coverage', '[证据] native 记录存在丢失/溢出，不能当成完整证据排除某类等待。')
        elif kind == 'watch_error':
            self.issues.add('独立监控报错')
            self.once(('watch_error',path.name), '[证据] 独立监控报错，请保留本轮日志检查。')

    def poll(self, final=False):
        paths = set()
        for pattern in ('timing_*.jsonl','native_*.jsonl','phase_*.watch.jsonl'):
            paths.update(self.directory.glob(pattern))
        for path in sorted(paths):
            try:
                stat = path.stat()
                old_inode,offset = self.offsets.get(path,(stat.st_ino,0))
                if old_inode != stat.st_ino or offset > stat.st_size:
                    self.issues.add(f'日志被替换或截断：{path.name}')
                    offset = 0
                # Snapshot an upper bound, so a live writer cannot make final polling endless.
                limit = stat.st_size if final else min(stat.st_size,offset+1024*1024)
                with path.open('rb') as source:
                    source.seek(offset)
                    while source.tell() < limit:
                        before = source.tell()
                        line = source.readline()
                        if not line.endswith(b'\n'):
                            source.seek(before)
                            break  # retry a partial append at the next poll
                        try:
                            event = json.loads(line)
                            if not isinstance(event,dict):
                                raise ValueError('event is not an object')
                            self.observe(path,event)
                        except (ValueError, UnicodeDecodeError, TypeError):
                            self.issues.add(f'无法解析记录：{path.name}')
                    self.offsets[path] = (stat.st_ino,source.tell())
            except OSError as exc:
                self.issues.add(f'读取失败：{path.name}: {exc.strerror}')
        if not final and time.monotonic()-self.last_progress >= 15:
            self.say(f"[证据进度] native计时={self.counts['native_parts']}条；≥500ms={self.counts['slow_500']}条；锁等待={self.counts['mutex_wait']}条；CUDA明细={self.counts['gpu_details']}条；有帧栈={self.counts['stack_with_frames']}次。")
            self.last_progress = time.monotonic()

    def finish(self):
        self.poll(final=True)
        messages = [
            f"[证据汇总] native就绪={'是' if self.native_ready else '未见就绪标记'}；四步计时={self.counts['native_parts']}条；≥60ms={self.counts['slow_60']}条；≥500ms={self.counts['slow_500']}条。",
            '[证据汇总] 各步记录：'+'；'.join(f'{name}={self.parts[name]}' for name in PARTS),
            f"[证据汇总] 锁等待={self.counts['mutex_wait']}条；持锁={self.counts['mutex_hold']}条；CUDA明细={self.counts['gpu_details']}条；覆盖/读取问题={len(self.issues)}项。",
            f"[证据汇总] 相机断流告警={self.counts['camera_drop']}次；超时触发={self.counts['stage_timeout']}次；抓栈尝试={self.counts['capture_begin']}次；正常退出且有帧={self.counts['stack_with_frames']}次；失败/超时/取消={self.counts['stack_failed']+self.counts['capture_timeout']+self.counts['capture_cancelled']}次。",
            '[证据汇总] 锁/CUDA明细为0不代表采集失败：仅记录达到阈值且被探针覆盖的调用，无需为凑齐类别重复测试。',
        ]
        if self.mode == 'baseline':
            messages.append('[证据汇总] 基线轮预期不抓栈。' if not self.counts['capture_begin'] else '[证据汇总] 异常：基线轮出现抓栈记录，需核查本轮配置。')
        elif not self.counts['stack_with_frames']:
            messages.append('[证据汇总] 本轮尚无正常退出且有帧的栈；先保留现有计时日志，区分未触发、取消或采集失败，勿盲目重复整轮。')
        if not self.counts['native_parts']:
            messages.append('[证据汇总] 尚未收到 native 四步计时，可能未进入行进或探针异常，本轮不能当作已完成的耗时对照。')
        elif not self.counts['slow_500']:
            messages.append('[证据汇总] 尚无已完成的≥500ms native阶段；请结合超时触发和未返回调用的栈判断，保留本轮对照数据。')
        messages.extend('[证据汇总] '+issue for issue in sorted(self.issues))
        for message in messages:
            self.say(message)
        (self.directory/'证据完整性.txt').write_text('\n'.join(messages)+'\n')
        result = dict(mode=self.mode,native_ready=self.native_ready,counts=dict(self.counts),
                      parts=dict(self.parts),max_wall_ms=self.max_wall,issues=sorted(self.issues))
        (self.directory/'证据完整性.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    metadata=args.directory/'run.json'
    mode=json.loads(metadata.read_text()).get('mode','unknown') if metadata.exists() else 'unknown'
    Evidence(args.directory,mode).finish()
