"""Native phase bridge and lock/CUDA ring reader. No SDK imports."""
import ctypes
import hashlib
import mmap
import os
from pathlib import Path
import struct
import subprocess

HEADER = struct.Struct('<8Q')
RECORD = struct.Struct('<16Q')
CAPACITY = 16384
MAGIC = 0x42304e4154495645
KINDS = ('unknown', 'native_phase', 'mutex_wait', 'mutex_hold', 'condition_wait',
         'cuda_stream_sync', 'cuda_device_sync', 'cuda_event_sync', 'cuda_alloc',
         'cuda_free', 'cuda_copy', 'driver_stream_sync', 'driver_context_sync',
         'cuda_alloc_pitch', 'cuda_alloc_async', 'cuda_free_async', 'cuda_copy_2d',
         'cuda_copy_2d_async', 'cuda_copy_peer_async', 'cuda_copy_symbol')


def build(directory):
    source = Path(__file__).parent/'native_probe'/'probe.c'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    output = directory/f'libb0_native_{digest}.so'
    subprocess.run(['cc', '-std=c11', '-O2', '-g', '-Wall', '-Wextra', '-Werror',
                    '-fPIC', '-shared', '-pthread', str(source), '-ldl', '-o', str(output)], check=True)
    return output


class Native:
    def __init__(self, directory, required=False):
        self.lib = None
        try:
            lib = ctypes.PyDLL(None)
            lib.b0_native_start.argtypes = [ctypes.c_char_p]
            lib.b0_native_start.restype = ctypes.c_int
            lib.b0_phase_begin.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
            lib.b0_phase_begin.restype = None
            lib.b0_phase_end.argtypes = []
            lib.b0_phase_end.restype = None
            error = lib.b0_native_start(os.fsencode(directory/f'native_{os.getpid()}.ring'))
            if error:
                raise OSError(error, os.strerror(error))
            self.lib = lib
        except (AttributeError, OSError):
            if required:
                raise RuntimeError('native probe 未正确预加载；停止本次测试，避免采集不完整证据')

    def begin(self, phase, frame):
        if self.lib:
            self.lib.b0_phase_begin(phase, frame)

    def end(self):
        if self.lib:
            self.lib.b0_phase_end()


class Reader:
    def __init__(self, path):
        self.file = open(path, 'r+b')
        self.buf = mmap.mmap(self.file.fileno(), 0)
        self.address = ctypes.addressof(ctypes.c_char.from_buffer(self.buf))
        self.api = None
        try:
            self.api = ctypes.PyDLL(None)
            self.api.b0_ring_head.argtypes = [ctypes.c_void_p]
            self.api.b0_ring_head.restype = ctypes.c_uint64
            self.api.b0_ring_record.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
            self.api.b0_ring_record.restype = ctypes.c_int
        except AttributeError:
            self.api = None
        self.cursor = 0
        header = HEADER.unpack_from(self.buf)
        if header[:2] != (MAGIC, 1):
            self.close()
            raise ValueError('unsupported native ring')

    def drain(self):
        header = HEADER.unpack_from(self.buf)
        head = self.api.b0_ring_head(self.address) if self.api else header[2]
        lost = max(0, head-self.cursor-CAPACITY)
        self.cursor += lost
        result = []
        while self.cursor < head:
            offset = HEADER.size + self.cursor % CAPACITY * RECORD.size
            expected = self.cursor + 1
            if self.api:
                copied = (ctypes.c_uint64 * 16)()
                if not self.api.b0_ring_record(self.address, self.cursor, copied):
                    break
                v = tuple(copied)
            else:
                first = struct.unpack_from('<Q', self.buf, offset)[0]
                if first != expected:
                    break  # standalone/offline fallback; writer must have stopped
                v = RECORD.unpack_from(self.buf, offset)
                if struct.unpack_from('<Q', self.buf, offset)[0] != first:
                    break
            _, kind, tid, phase, frame, obj, peer, caller, start, end, cpu, rc, acquired, *_ = v
            result.append(dict(kind=KINDS[kind], tid=tid, phase_id=phase, frame=frame,
                               object=hex(obj), peer_tid=peer, caller=hex(caller),
                               start_ns=start, end_ns=end, wall_ms=(end-start)/1e6,
                               cpu_ms=cpu/1e6, result=ctypes.c_int64(rc).value,
                               owner_acquired_ns=acquired))
            self.cursor += 1
        return result, dict(ring_lost=lost, lock_table_overflow=header[3], writer_drops=header[4])

    def close(self):
        self.buf.close()
        self.file.close()


def track_parts(tracker, timestamp, images, internals, probe):
    """Exact default Tracker.track sequence, with separately visible native calls."""
    with probe.native_phase('odom_track'):
        pose = tracker.odom.track(timestamp, images, None, None, internals)
    slam_pose = None
    if tracker.slam and pose.world_from_rig:
        with probe.native_phase('odom_get_state'):
            state = tracker.odom.get_state()
        with probe.native_phase('slam_track'):
            tracker.slam.track(state, None)
        with probe.native_phase('slam_get_pose'):
            slam_pose = tracker.slam.get_pose()
    return pose, slam_pose
