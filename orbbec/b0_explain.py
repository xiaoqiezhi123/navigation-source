"""Evidence-based tracker stall report. Unknown means more evidence is required."""
import argparse
import bisect
import json
from pathlib import Path
import re
import subprocess


def lines(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text(errors='replace').splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return result


def overlap(a, b):
    return max(0, min(a['end_ns'], b['end_ns'])-max(a['start_ns'], b['start_ns']))/1e6


def covered(interval, events):
    spans = sorted((max(interval['start_ns'], e['start_ns']), min(interval['end_ns'], e['end_ns']))
                   for e in events if overlap(interval, e))
    end = total = 0
    for lo, hi in spans:
        total += max(0, hi-max(lo,end))
        end = max(end,hi)
    return total/1e6


class Symbols:
    def __init__(self, directory, pid):
        self.ranges = []
        self.cache = {}
        self.directory = directory
        path = directory/f'maps_{pid}.txt'
        if path.exists():
            for line in path.read_text().splitlines():
                parts = line.split()
                if len(parts) >= 6 and parts[1].startswith('r-x') and parts[-1].startswith('/'):
                    lo,hi = (int(v,16) for v in parts[0].split('-'))
                    self.ranges.append((lo,hi,int(parts[2],16),parts[-1]))

    def name(self, address):
        value = int(address,16)
        for lo,hi,offset,path in self.ranges:
            if not lo <= value < hi:
                continue
            relative = value-lo+offset
            label = f'{path}+0x{relative:x}'
            if path not in self.cache:
                self.cache[path] = ([],[])
                source = Path(path)
                # Never resolve a cuVSLAM address against a different installed build.
                if source.name == 'libcuvslam.so':
                    expected = self.directory/'native_build_id.txt'
                    now = subprocess.run(['readelf','-n',path],capture_output=True,text=True).stdout
                    ids = lambda s: re.findall(r'Build ID:\s*(\w+)',s)
                    if not expected.exists() or ids(expected.read_text()) != ids(now):
                        return label+' [BuildID未验证，仅保留模块偏移]'
                if source.exists():
                    proc = subprocess.run(['nm','-n','-S','-C','--defined-only',path],capture_output=True,text=True)
                    functions = []
                    for line in proc.stdout.splitlines():
                        parts=line.split(None,3)
                        if len(parts)==4 and parts[2] in ('t','T','w','W'):
                            try:
                                functions.append((int(parts[0],16),int(parts[1],16),parts[3]))
                            except ValueError:
                                pass
                    self.cache[path] = ([v[0] for v in functions],functions)
            addresses,functions = self.cache[path]
            pos = bisect.bisect_right(addresses,relative)-1
            if pos >= 0 and relative < functions[pos][0]+functions[pos][1]:
                return label+' '+functions[pos][2]+f'+0x{relative-functions[pos][0]:x}'
            return label
        return address


def classify(phase, native, watches):
    same = [r for r in native if r.get('tid')==phase['tid'] and 'start_ns' in r and overlap(phase,r)]
    waits = [r for r in same if r['kind']=='mutex_wait']
    gpu = [r for r in same if r['kind'].startswith(('cuda_','driver_'))]
    conditions = [r for r in same if r['kind']=='condition_wait']
    wall = phase['wall_ms']
    result = dict(phase=phase.get('phase',phase.get('phase_id')), frame=phase['frame'], tid=phase['tid'],
                  start_ns=phase['start_ns'],end_ns=phase['end_ns'],wall_ms=wall,cpu_ms=phase['cpu_ms'],
                  cpu_ratio=phase['cpu_ms']/max(wall,.001), cause='unresolved', evidence=[])
    # The grab interval includes launch/attach/detach; conservatively mark all overlaps.
    begin = None
    for w in sorted(watches,key=lambda e:e.get('mono_ns',0)):
        if w['kind']=='capture_begin':
            begin=w['mono_ns']
        elif w['kind'] in ('capture_end','capture_timeout','capture_cancelled') and begin is not None:
            if min(phase['end_ns'],w['mono_ns']) > max(phase['start_ns'],begin):
                result['debugger_affected']=True
            begin=None
    if begin is not None and begin < phase['end_ns']:
        result['debugger_affected']=True
    result['mutex_wait_ms']=covered(phase,waits)
    result['gpu_api_ms']=covered(phase,gpu)
    result['condition_wait_ms']=covered(phase,conditions)
    if result.get('debugger_affected'):
        result['cause']='debugger_affected'
    elif result['mutex_wait_ms'] >= .5*wall:
        result['cause']='mutex_wait'
        for wait in waits:
            holds=[h for h in native if h['kind']=='mutex_hold' and h['object']==wait['object'] and overlap(wait,h)]
            result['evidence'].append(dict(wait=wait, holders=holds,
                                          holder_activity=[e for h in holds for e in native
                                                           if e.get('tid')==h['tid'] and e.get('kind','').startswith(('cuda_','driver_'))
                                                           and 'start_ns' in e and overlap(e,h)]))
    elif result['gpu_api_ms'] >= .5*wall:
        result['cause']='gpu_api_block'
        result['evidence']=gpu
    elif result['condition_wait_ms'] >= .5*wall:
        result['cause']='condition_wait'
        result['evidence']=conditions
    elif result['cpu_ratio'] >= .7:
        result['cause']='cpu_busy'
    samples=[s for w in watches if w['kind']=='stage_timeout' for s in w.get('samples',[])
             if s['tid']==phase['tid'] and phase['start_ns']<=s['mono_ns']<=phase['end_ns']]
    if len(samples)>1:
        queue_ms=(samples[-1]['queue_ns']-samples[0]['queue_ns'])/1e6
        result['observed_runqueue_ms']=max(0,queue_ms)
        if result['cause']=='unresolved' and queue_ms>=wall*.5:
            result['cause']='cpu_runqueue_delay'
    return result


CAUSES = dict(mutex_wait='互斥锁等待',gpu_api_block='CUDA/驱动 API 内阻塞（尚不能区分 GPU 执行和驱动/资源等待）',
              condition_wait='条件变量等待（包含重新获取关联锁的时间）',cpu_busy='本线程 CPU 忙（需结合 native 栈区分求解、拷贝和自旋）',
              cpu_runqueue_delay='CPU 运行队列等待',debugger_affected='与抓栈时间重叠，不作为原始断流根因',
              unresolved='证据不足，暂不判定')


def report(directory):
    findings=[]
    for source in directory.glob('native_*.jsonl'):
        pid=source.stem.split('_')[1]
        native=lines(source)
        watches=lines(directory/f'phase_{pid}.watch.jsonl')
        timing=lines(directory/f'timing_{pid}.jsonl')
        symbols=Symbols(directory,pid)
        for event in native:
            if event.get('caller') and event['caller']!='0x0':
                event['caller_name']=symbols.name(event['caller'])
        for phase in native:
            if phase['kind']!='native_phase' or phase['wall_ms']<60:
                continue
            item=classify(phase,native,watches)
            item['pid']=int(pid)
            # Drops are observed after the delayed frame. Record adjacency rather than asserting causality.
            adjacent=[r for r in timing if r['kind']=='camera_drop' and
                      0<=r.get('detection_ns',0)-phase['end_ns']<=2_000_000_000]
            item['following_drop_messages']=[r['message'] for r in adjacent[:2]]
            item['coverage_warnings']=[r for r in native if r['kind']=='coverage_loss']
            if item['coverage_warnings']:
                item['coverage_incomplete']=True
            findings.append(item)
    text=['tracker 内部阻塞证据报告',
          '原因分类描述被测调用的阻塞方式；具体修复仍需结合调用栈、调用地址及实机复测。',
          '仅记录超过60ms的native四步；互斥锁/CUDA明细阈值2ms。缺失记录不等于没有等待。','']
    for item in findings:
        text.append(f"PID={item['pid']} frame={item['frame']} tid={item['tid']} {item['phase']} "
                    f"墙钟={item['wall_ms']:.1f}ms CPU={item['cpu_ms']:.1f}ms → {CAUSES[item['cause']]}")
        if item.get('coverage_incomplete'):
            text.append('  记录存在丢失/锁表溢出，证据不完整。')
        for evidence in item['evidence']:
            if 'wait' in evidence:
                w=evidence['wait']
                text.append(f"  锁={w['object']} 等待={w['wall_ms']:.1f}ms 调用={w.get('caller_name',w['caller'])}")
                for holder in evidence['holders']:
                    text.append(f"  对应持锁线程={holder['tid']} 持有={holder['wall_ms']:.1f}ms CPU={holder['cpu_ms']:.1f}ms 调用={holder.get('caller_name',holder['caller'])}")
                for activity in evidence['holder_activity']:
                    text.append(f"  持锁期间 {activity['kind']}={activity['wall_ms']:.1f}ms")
            else:
                text.append(f"  {evidence['kind']}={evidence['wall_ms']:.1f}ms 调用={evidence.get('caller_name',evidence['caller'])}")
        if item['cause']=='cpu_busy':
            text.append('  请在本帧超时抓栈中确认是否为 IMU SBA/PnP/三角化；仅CPU比例不指定算法。')
        if item['cause']=='unresolved':
            text.append('  需要核查对应超时栈、覆盖范围及调度样本；不能据此排除锁/GPU。')
        for message in item['following_drop_messages']:
            text.append('  随后告警：'+message)
    if not findings:
        text.append('没有可分析的>=60ms native四步记录；请确认使用新入口完成测试且正常收尾。')
    (directory/'tracker原因报告.json').write_text(json.dumps(findings,ensure_ascii=False,indent=2))
    (directory/'tracker原因报告.txt').write_text('\n'.join(text)+'\n')
    return findings


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    findings=report(args.directory)
    print(args.directory/'tracker原因报告.txt')
