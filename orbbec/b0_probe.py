"""Low impact phase telemetry; watchdog runs outside the camera process/GIL."""
import argparse
import collections
import contextlib
import json
import mmap
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import threading
import time
from b0_native import Native, Reader

PHASES = ('idle', 'wait_frames', 'get_frames', 'convert_images', 'register_imu',
          'track', 'extract_result', 'publish_result', 'odom_track',
          'odom_get_state', 'slam_track', 'slam_get_pose')
STATE = struct.Struct('<8Q')  # sequence, pid, birth ticks, tid, phase, start, frame start, frame id


def birth(pid):
    try:
        return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def emit(path, **event):
    event.update(wall_ns=time.time_ns(), mono_ns=time.monotonic_ns())
    with open(path, 'a') as f:
        f.write(json.dumps(event, ensure_ascii=False) + '\n')


def read_state(buf):
    first = struct.unpack_from('<Q', buf)[0]
    if first % 2:
        return None
    values = STATE.unpack_from(buf)
    return values if first == struct.unpack_from('<Q', buf)[0] == values[0] else None


class Probe:
    def __init__(self, log=None, snapshot=None):
        self.directory = Path(os.environ.get('B0_RUN_DIR', Path(__file__).parent / 'b0_runs'))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.native = Native(self.directory, required=os.environ.get('B0_NATIVE_REQUIRED') == '1')
        self.pid = os.getpid()
        self.path = self.directory / f'phase_{self.pid}.state'
        self.file = open(self.path, 'w+b')
        self.file.truncate(STATE.size)
        self.buf = mmap.mmap(self.file.fileno(), STATE.size)
        self.seq = self.frame = self.frame_start = 0
        self.started = time.monotonic_ns()
        self.phase = 0
        self.stats = collections.defaultdict(lambda: [0, 0, 0])
        self.events = collections.deque(maxlen=2048)
        self.log, self.snapshot = log, snapshot
        self.source_timestamp_ns = 0
        self.drops = 0
        self.stop = threading.Event()
        (self.directory / f'maps_{self.pid}.txt').write_text(Path('/proc/self/maps').read_text())
        self._set(0)
        self.worker = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'watch',
                                       str(self.path), '--mode', os.environ.get('B0_MODE', 'baseline')],
                                      stdin=subprocess.DEVNULL, close_fds=True)
        ready = self.path.with_suffix('.ready')
        deadline = time.monotonic() + 3
        try:
            while True:
                try:
                    if ready.read_text() == str(birth_cached(self.pid)):
                        break
                except OSError:
                    pass
                if self.worker.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('独立监控未就绪，停止采集以避免缺失阻塞证据')
                time.sleep(.01)
        except BaseException:
            self.worker.terminate()
            try:
                self.worker.wait(3)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()
            raise
        self.writer = threading.Thread(target=self._write, daemon=True, name='phase-log')
        self.writer.start()
        emit(self.directory/f'timing_{self.pid}.jsonl', kind='probe_ready',
             native_enabled=bool(self.native.lib), native_threshold_ms=2,
             coverage='four native API phases; pthread mutex/condition; listed CUDA APIs; hidden/static/internal calls may bypass hooks')

    def _set(self, phase):
        self.seq += 2
        struct.pack_into('<Q', self.buf, 0, self.seq - 1)
        STATE.pack_into(self.buf, 0, self.seq - 1, self.pid, birth_cached(self.pid),
                        threading.get_native_id(), phase, time.monotonic_ns(), self.frame_start, self.frame)
        struct.pack_into('<Q', self.buf, 0, self.seq)

    def enter(self, name):
        now = time.monotonic_ns()
        elapsed = now - self.started
        if self.phase:
            stat = self.stats[PHASES[self.phase]]
            stat[0] += 1
            stat[1] += elapsed
            stat[2] = max(stat[2], elapsed)
            if elapsed >= 60_000_000:
                self.events.append(dict(kind='slow_phase', phase=PHASES[self.phase],
                                        duration_ms=elapsed / 1e6, frame=self.frame,
                                        start_ns=self.started, end_ns=now))
        self.phase = PHASES.index(name)
        if name == 'idle':
            if self.frame_start:
                duration = now-self.frame_start
                stat = self.stats['frame_total']
                stat[0] += 1
                stat[1] += duration
                stat[2] = max(stat[2], duration)
                if duration >= 60_000_000:
                    self.events.append(dict(kind='slow_frame', frame=self.frame,
                                            start_ns=self.frame_start, end_ns=now,
                                            duration_ms=duration/1e6))
            self.frame_start = 0
        elif not self.frame_start:
            self.frame += 1
            self.frame_start = now
        self.started = now
        self._set(self.phase)

    @contextlib.contextmanager
    def native_phase(self, name):
        self.enter(name)
        wall = time.monotonic_ns()
        cpu = time.thread_time_ns()
        self.native.begin(PHASES.index(name), self.frame)
        try:
            yield
        finally:
            self.native.end()
            end = time.monotonic_ns()
            self.events.append(dict(kind='tracker_part', phase=name, frame=self.frame,
                                    tid=threading.get_native_id(), start_ns=wall, end_ns=end,
                                    wall_ms=(end-wall)/1e6,
                                    cpu_ms=(time.thread_time_ns()-cpu)/1e6,
                                    source_timestamp_ns=self.source_timestamp_ns))

    def frame_info(self, timestamp):
        self.source_timestamp_ns = timestamp

    def event(self, message):
        self.drops += 1
        self.events.append(dict(kind='camera_drop', message=message, frame=self.frame,
                                detection_ns=time.monotonic_ns(),
                                source_timestamp_ns=self.source_timestamp_ns))

    def _write(self):
        path = self.directory / f'timing_{self.pid}.jsonl'
        last = time.monotonic()
        while True:
            self.stop.wait(.1)
            try:
                while self.events:
                    item = self.events.popleft()
                    emit(path, **item)
                    if item['kind'] == 'camera_drop' and self.log:
                        self.log(item['message'], to_terminal=True)
                        if self.snapshot:
                            self.log(self.snapshot())
                if time.monotonic() - last >= 15 or self.stop.is_set():
                    stats = {k: list(v) for k, v in self.stats.copy().items()}
                    emit(path, kind='phase_totals', stats=stats,
                         units='count,total_ns,max_ns', queue_limit=2048, camera_drops=self.drops)
                    last = time.monotonic()
            except Exception as exc:
                print(f'[B0] telemetry write failed: {exc}', file=sys.stderr)
            if self.stop.is_set() and not self.events:
                break

    def close(self):
        self.enter('idle')
        self.stop.set()
        self.writer.join(3)
        self.worker.terminate()
        try:
            self.worker.wait(4)
        except subprocess.TimeoutExpired:
            self.worker.kill()
            self.worker.wait()
        self.buf.close()
        self.file.close()


_BIRTH = {}
def birth_cached(pid):
    if pid not in _BIRTH:
        _BIRTH[pid] = birth(pid) or 0
    return _BIRTH[pid]


class Gate:
    def __init__(self, threshold=.5, cooldown=60, maximum=3):
        self.threshold, self.cooldown, self.maximum = threshold, cooldown, maximum
        self.seen = None
        self.last = -float('inf')
        self.count = 0

    def detect(self, state, now):
        if not state or not state[4]:
            return None
        _, pid, ticks, tid, phase, start, frame_start, frame = state
        key = (pid, ticks, frame)
        age = (now - min(start, frame_start or start)) / 1e9
        if age < self.threshold or self.seen == key:
            return None
        self.seen = key
        return dict(pid=pid, ticks=ticks, tid=tid, phase=PHASES[phase], frame=frame,
                    elapsed_ms=(now-start)/1e6, frame_elapsed_ms=age*1000, phase_start_ns=start)

    def capture_allowed(self, now):
        if self.count >= self.maximum or now - self.last < self.cooldown:
            return False
        self.count += 1
        self.last = now
        return True


def capture(state, target, out, stripped=None, timeout=4, cancelled=None):
    pid, ticks = target['pid'], target['ticks']
    if birth(pid) != ticks:
        return
    begin = time.monotonic_ns()
    emit(out, kind='capture_begin', **target)
    maps = Path(f'/proc/{pid}/maps').read_text()
    commands = ['gdb', '-nx', '-nh', '-q', '-batch',
                '-iex', 'set auto-solib-add off', '-iex', 'set debuginfod enabled off',
                '-iex', 'set auto-load off', '-ex', 'set pagination off',
                '-ex', f'attach {pid}']
    # A separate stripped ELF retains unwind tables and avoids loading 600MB DWARF while stopped.
    if stripped:
        for line in maps.splitlines():
            fields = line.split()
            if len(fields) >= 6 and fields[-1].endswith('/libcuvslam.so') and int(fields[2], 16) == 0:
                base = fields[0].split('-')[0]
                commands += ['-ex', f'add-symbol-file "{stripped}" -o 0x{base}']
                break
    # Interposed mutex/CUDA frames also need unwind information. This sidecar
    # is small; loading it prevents the wrapper from truncating the native chain.
    for line in maps.splitlines():
        fields = line.split()
        if len(fields) >= 6 and Path(fields[-1]).name.startswith('libb0_native_') and int(fields[2],16)==0:
            base = fields[0].split('-')[0]
            commands += ['-ex', f'add-symbol-file "{fields[-1]}" -o 0x{base}']
            break
    commands += ['-ex', 'info threads', '-ex', 'thread apply all bt 32', '-ex', 'detach']
    raw = str(out) + '.stacks.log'
    try:
        with open(raw, 'a') as f:
            f.write(f'\n===== timeout phase={target["phase"]} tid={target["tid"]} mono_ns={begin} =====\n{maps}\n')
            f.flush()
            output_offset = f.tell()
            proc = subprocess.Popen(commands, stdout=f, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + timeout
                while proc.poll() is None:
                    if cancelled and cancelled():
                        raise KeyboardInterrupt
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(commands, timeout)
                    try:
                        proc.wait(timeout=min(.05, remaining))
                    except subprocess.TimeoutExpired:
                        pass
            except BaseException:
                proc.terminate()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
        with open(raw, errors='replace') as captured:
            captured.seek(output_offset)
            has_frames = any(line.startswith('#0 ') for line in captured)
        emit(out, kind='capture_end', returncode=proc.returncode, has_frames=has_frames,
             elapsed_ms=(time.monotonic_ns()-begin)/1e6, raw=raw)
    except subprocess.TimeoutExpired:
        emit(out, kind='capture_timeout', elapsed_ms=(time.monotonic_ns()-begin)/1e6)
    except KeyboardInterrupt:
        emit(out, kind='capture_cancelled', elapsed_ms=(time.monotonic_ns()-begin)/1e6)
        raise
    # Do not queue the old event; a resumed frame must be a fresh detection.


def thread_sample(pid, tid):
    base = Path(f'/proc/{pid}/task/{tid}')
    try:
        run, queue, switches = map(int, (base/'schedstat').read_text().split())
        stat = (base/'stat').read_text().rsplit(')', 1)[1].split()
        return dict(mono_ns=time.monotonic_ns(), tid=tid, run_ns=run, queue_ns=queue,
                    slices=switches, state=stat[0], wchan=(base/'wchan').read_text().strip())
    except (OSError, ValueError, IndexError):
        return None


def watch(path, mode, threshold=.5, cooldown=60, maximum=3):
    out = path.with_suffix('.watch.jsonl')
    gate = Gate(threshold, cooldown, maximum)
    stopping = False
    def stop(_sig, _frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    stripped = os.environ.get('B0_UNWIND_ELF')
    reader = None
    last_overflow = (0, 0)
    samples = collections.deque(maxlen=80)
    ring_path = path.parent / path.name.replace('phase_', 'native_').replace('.state', '.ring')
    native_out = ring_path.with_suffix('.jsonl')
    try:
        if ring_path.exists():
            reader = Reader(ring_path)
        with open(path, 'r+b') as f, mmap.mmap(f.fileno(), STATE.size) as buf:
            initial = read_state(buf)
            if not initial:
                raise RuntimeError('initial phase state not published')
            path.with_suffix('.ready').write_text(str(initial[2]))
            while not stopping:
                state = read_state(buf)
                if state and birth(state[1]) != state[2]:
                    break
                if reader:
                    records, health = reader.drain()
                    for record in records:
                        record['phase'] = PHASES[record['phase_id']]
                        emit(native_out, **record)
                    if health['ring_lost'] or (health['lock_table_overflow'], health['writer_drops']) != last_overflow:
                        emit(native_out, kind='coverage_loss', **health)
                        last_overflow = (health['lock_table_overflow'], health['writer_drops'])
                if state and state[4] in (5, 8, 9, 10, 11):
                    sample = thread_sample(state[1], state[3])
                    if sample:
                        samples.append(sample)
                event = gate.detect(state, time.monotonic_ns())
                if event:
                    emit(out, kind='stage_timeout', mode=mode, samples=list(samples), **event)
                    samples.clear()
                    if mode == 'stack' and gate.capture_allowed(time.monotonic()):
                        # Re-read immediately, to reject a phase that completed since detection.
                        if read_state(buf) == state and birth(state[1]) == state[2]:
                            capture(state, event, out, stripped, cancelled=lambda: stopping)
                time.sleep(.025)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        emit(out, kind='watch_error', error=str(exc))
        raise
    finally:
        if reader:
            records, health = reader.drain()
            for record in records:
                record['phase'] = PHASES[record['phase_id']]
                emit(native_out, **record)
            emit(native_out, kind='coverage_final', **health)
            reader.close()
        emit(out, kind='watch_exit')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['watch'])
    parser.add_argument('path', type=Path)
    parser.add_argument('--mode', choices=['baseline', 'stack'], default='baseline')
    args = parser.parse_args()
    watch(args.path, args.mode)
