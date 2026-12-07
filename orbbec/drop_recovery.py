"""Diagnostic-only recovery permission gate. No camera/SDK dependencies."""
import math
import time


class DropRecoveryGate:
    """A recovery cannot start until its own downstream stop is acknowledged."""

    def __init__(self, settle_s, ack_timeout_s=12.0):
        if not math.isfinite(settle_s) or settle_s < 0:
            raise ValueError('drop-settle-s 必须是非负有限数')
        self.settle_s = settle_s
        self.ack_timeout_s = ack_timeout_s
        self.recovery_id = None
        self.phase = 'idle'
        self.deadline = 0.0

    @property
    def active(self):
        return self.phase in ('waiting', 'settling', 'running')

    @property
    def running(self):
        return self.phase == 'running'

    def request(self, now):
        if self.active:
            raise RuntimeError('已有断流恢复请求')
        self.recovery_id = str(time.monotonic_ns())
        self.phase = 'waiting'
        self.deadline = now + self.ack_timeout_s
        return self.recovery_id

    def grant(self, recovery_id, now):
        if recovery_id != self.recovery_id or self.phase != 'waiting' or now >= self.deadline:
            return False
        self.phase = 'settling'
        self.deadline = now + self.settle_s
        return True

    def expired(self, now):
        return self.phase == 'waiting' and now >= self.deadline

    def ready(self, now):
        return self.phase == 'settling' and now >= self.deadline

    def begin(self):
        if self.phase != 'settling':
            raise RuntimeError('没有本次停车确认')
        self.phase = 'running'

    def cancel(self, recovery_id):
        if recovery_id != self.recovery_id or not self.active:
            return False
        self.phase = 'cancelled'
        return True

    def finish(self):
        self.phase = 'idle'
