Diagnostic sidecar only. Do not LD_PRELOAD into ordinary production runs.
The supervised baseline/stack launchers compile probe.c into a fresh per-run library
and preload it only through run_vio_tasknav_finally_diag.sh.

No cuVSLAM build, installation change, extra CUDA synchronization, lock ordering,
or solver configuration change is performed. The probe does add measurement overhead.
Use baseline and stack on the same installed native build.

Ring ABI v1: 64-byte header, 16384 records of 128 bytes. Producers reserve slots
without blocking and publish with a release store. Live ARM64 readers use the C
acquire-load accessor; the raw Python struct fallback is for stopped/offline writers.
Lock table: bounded 65536 entries, 32 probes, no allocation or diagnostic lock.
Buffer/table saturation is recorded, not silently treated as evidence of no wait.
Only explicit b0_native_start activates recording. Inherited preload in watchdog,
gdb or tegrastats does not activate a recorder.

The native API intervals include the actual original call and preserve its return
value. Mutex hold intervals exclude pthread_cond_wait/timedwait sleeps. Recursive
mutex depth is tracked. Hidden/static library calls may bypass symbol interposition.
The caller range filter covers libcuvslam and calls in the four tracked native phases.
CUDA measurements describe host API latency, not GPU kernel execution time.
Use raw logs plus b0_explain.py and the timeout stack; do not infer an exact solver
or a GPU fault merely from low CPU or from a lock API appearing in one sample.
