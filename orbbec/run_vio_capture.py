"""Run the existing dual-resolution flow under capture adapters, without a controller."""
import os
from pathlib import Path
import shutil
import sys

import pyorbbecsdk as sdk
import run_vio_tasknav_finally_diag as diag
from capture_dataset import atomic_json
from capture_runtime import CaptureManager, NativeSnapshot, install


def main():
    directory = Path(os.environ['CUVSLAM_CAPTURE_DIR'])
    library = Path(os.environ['CUVSLAM_CAPTURE_LIB'])
    manager = CaptureManager(directory, sdk, NativeSnapshot(library))
    install(diag, manager)
    manager.writer.emit('capture_start', sdk='pyorbbecsdk', algorithm='existing_diag', controller=False)
    print('[采集] 三部分已启用：SDK 原始数据 / tracker 输入与事件 / 初始化 SBA 快照', flush=True)
    print('[采集] 不启动调度器、SRU 或底盘控制，不发送 UDP 位姿。底盘由独立键盘终端遥控。', flush=True)
    try:
        # The parent is the session owner. Record exactly which private library is mapped.
        mappings = [line.strip() for line in Path('/proc/self/maps').read_text().splitlines()
                    if 'libcuvslam.so' in line]
        if not mappings or any(str(library.resolve()) not in line for line in mappings):
            raise RuntimeError('实际加载库不是独立采集库，停止本轮')
        atomic_json(directory/'native_mapping.json', mappings)
        diag.main()
    finally:
        try:
            manager.close()
        finally:
            if diag.DIAG_LOG_PATH and Path(diag.DIAG_LOG_PATH).is_file():
                shutil.copy2(diag.DIAG_LOG_PATH, directory/'diagnostics/cuvslam.log')


if __name__ == '__main__':
    main()
