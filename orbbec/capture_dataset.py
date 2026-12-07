"""Hardware-independent bounded input recorder and integrity checks."""
import json
import os
from pathlib import Path
import queue
import threading
import time
import zlib


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+'.part')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


class DatasetWriter:
    def __init__(self, directory, max_items=2048, max_bytes=128*1024*1024, chunk_bytes=256*1024*1024):
        self.directory = Path(directory)
        (self.directory/'tracker_inputs').mkdir(parents=True, exist_ok=True)
        self.queue = queue.Queue(max_items)
        self.max_bytes = max_bytes
        self.chunk_bytes = chunk_bytes
        self.lock = threading.Lock()
        self.enqueued = self.written = self.dropped = self.queued_bytes = 0
        self.error = None
        self.closed = False
        self.worker = threading.Thread(target=self._run, name='capture-writer', daemon=True)
        self.worker.start()

    def check(self):
        if self.error:
            raise RuntimeError('采集写盘失败，停止本轮以免生成伪完整数据：'+self.error)

    def emit(self, kind, images=None, **data):
        self.check()
        # Only API input arrays are copied; raw streams are recorded by SDK native RecordDevice.
        arrays = [a.copy(order='C') for a in images] if images is not None else []
        size = sum(a.nbytes for a in arrays)
        with self.lock:
            if self.closed:
                raise RuntimeError('采集器已关闭')
            if self.queued_bytes+size > self.max_bytes or self.queue.full():
                self.dropped += 1
                self.error = '输入记录缓冲区已满'
                raise RuntimeError(self.error)
            self.enqueued += 1
            value = dict(seq=self.enqueued, kind=kind, monotonic_ns=time.monotonic_ns(),
                         wall_time_ns=time.time_ns(), **data)
            self.queued_bytes += size
            self.queue.put_nowait((value, arrays, size))
        return value['seq']

    def _run(self):
        chunk = None
        index = -1
        position = 0
        try:
            with (self.directory/'events.jsonl').open('w') as events, \
                    (self.directory/'tracker_inputs/calls.jsonl').open('w') as calls:
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    value, arrays, size = item
                    if arrays:
                        value['images'] = []
                        for a in arrays:
                            if chunk is None or position+a.nbytes > self.chunk_bytes:
                                if chunk:
                                    chunk.close()
                                index += 1
                                name = f'tracker_inputs/images_{index:05d}.bin'
                                chunk = (self.directory/name).open('wb', buffering=0)
                                position = 0
                            data = memoryview(a).cast('B')
                            value['images'].append(dict(file=name, offset=position, nbytes=a.nbytes,
                                                       dtype=a.dtype.str, shape=list(a.shape),
                                                       crc32=zlib.crc32(data)))
                            while data:
                                count = chunk.write(data)
                                if not count:
                                    raise OSError('短写：图像数据未写入')
                                data = data[count:]
                            position += a.nbytes
                    line = json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n'
                    events.write(line)
                    if value['kind'].startswith('api_') or value['kind'].startswith('tracker_'):
                        calls.write(line)
                    with self.lock:
                        self.written += 1
                        self.queued_bytes -= size
                    if self.written % 128 == 0:
                        events.flush()
                        calls.flush()
                events.flush()
                calls.flush()
        except Exception as exc:
            self.error = repr(exc)
        finally:
            if chunk:
                chunk.close()

    def close(self):
        with self.lock:
            if self.closed:
                return self.stats()
            self.closed = True
        while self.worker.is_alive():
            try:
                self.queue.put(None, timeout=.2)
                break
            except queue.Full:
                continue
        self.worker.join(timeout=30)
        if self.worker.is_alive():
            self.error = self.error or '采集写盘线程退出超时'
        result = self.stats()
        atomic_json(self.directory/'writer_status.json', result)
        return result

    def stats(self):
        return dict(enqueued=self.enqueued, written=self.written, dropped=self.dropped,
                    error=self.error, queued_bytes=self.queued_bytes)


def inspect_inputs(directory, verify_bytes=True):
    directory = Path(directory)
    counts, errors, pending = {}, [], {}
    imu, tracks = {}, {}
    last_seq = 0
    for line in (directory/'events.jsonl').read_text().splitlines():
        value = json.loads(line)
        kind = value['kind']
        counts[kind] = counts.get(kind, 0)+1
        if value['seq'] != last_seq+1:
            errors.append('事件序号不连续')
        last_seq = value['seq']
        if kind == 'api_imu':
            key = value['tracker_id']
            ts = value['timestamp_ns']
            if ts < imu.get(key, -1) or ts < tracks.get(key, -1):
                errors.append(f'tracker {key} IMU 注册时间倒退')
            imu[key] = ts
        if kind == 'api_track_begin':
            key = value['tracker_id']
            ts = value['timestamp_ns']
            if ts < imu.get(key, -1) or ts <= tracks.get(key, -1):
                errors.append(f'tracker {key} 图像调用时间倒退')
            tracks[key] = ts
            pending[value['call_id']] = value
            for im in value['images']:
                target = (directory/im['file']).resolve()
                if not target.is_relative_to(directory.resolve()):
                    raise ValueError('输入索引越过采集目录')
                if target.stat().st_size < im['offset']+im['nbytes']:
                    errors.append('图像块截断')
                elif verify_bytes:
                    with target.open('rb') as f:
                        f.seek(im['offset'])
                        if zlib.crc32(f.read(im['nbytes'])) != im['crc32']:
                            errors.append('图像校验失败')
        if kind == 'api_track_end':
            if value['call_id'] not in pending:
                errors.append('缺少 track 开始事件')
            pending.pop(value['call_id'], None)
    if pending:
        errors.append(f'{len(pending)} 次 track 没有结束记录')
    return dict(counts=counts, errors=errors, trackers=len(tracks))
