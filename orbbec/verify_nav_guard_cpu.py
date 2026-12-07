"""Compile/run CPU-only guard tests; never loads a camera or sends robot commands."""
from pathlib import Path
import hashlib
import subprocess
import tempfile


def main():
    here=Path(__file__).resolve().parent
    root=here.parents[1]
    build=Path(tempfile.gettempdir())/'nav_guard_cpu_checks'
    build.mkdir(exist_ok=True)
    includes=['-I'+str(p) for p in [here,root/'libs',root/'build/_deps/eigen-src',root/'build/_deps/circularbuffer-src']]
    flags=['-std=c++17','-O0','-ffunction-sections','-fdata-sections']
    sources=[here/'test_nav_imu_guard.cpp',root/'libs/imu/imu_preintegration.cpp',
             root/'libs/imu/imu_sba_problem.cpp',root/'libs/common/imu_calibration.cpp',root/'libs/common/imu_measurement.cpp',
             root/'libs/math/twist.cpp']
    objects=[]
    for source in sources:
        digest=hashlib.sha256(source.read_bytes())
        if source.parent==here:
            digest.update((here/'nav_imu_guard.hpp').read_bytes());digest.update((here/'imu_height_native.hpp').read_bytes())
        obj=build/(source.stem+'_'+digest.hexdigest()[:12]+'.o')
        if not obj.exists():
            subprocess.run(['/usr/bin/c++',*flags,*includes,'-c',str(source),'-o',str(obj)],check=True)
        objects.append(str(obj))
    executable=build/'test_nav_imu_guard'
    subprocess.run(['/usr/bin/c++','-Wl,--gc-sections',*objects,'-o',str(executable)],check=True)
    subprocess.run([str(executable)],check=True)
    subprocess.run([str(executable),"limited"],check=True)


if __name__=='__main__':main()
