"""Summarize baseline/stack runs, with debugger overlap explicitly counted."""
import argparse
import json
from pathlib import Path


def summarize(directory):
    timings = [json.loads(line) for p in directory.glob('timing_*.jsonl') for line in p.read_text().splitlines()]
    watches = [json.loads(line) for p in directory.glob('*.watch.jsonl') for line in p.read_text().splitlines()]
    windows = []
    begin = None
    for item in sorted(watches, key=lambda v: v['mono_ns']):
        if item['kind']=='capture_begin':
            begin=item['mono_ns']
        elif item['kind'] in ('capture_end','capture_timeout','capture_cancelled') and begin is not None:
            windows.append((begin,item['mono_ns']))
            begin=None
    totals = {}
    drops = 0
    # Keep the last cumulative summary per process, then sum across scheduler restarts.
    for p in directory.glob('timing_*.jsonl'):
        last = [json.loads(line) for line in p.read_text().splitlines() if 'phase_totals' in line]
        if not last:continue
        drops += last[-1]['camera_drops']
        for phase,(count,total,maximum) in last[-1]['stats'].items():
            old=totals.setdefault(phase,[0,0,0])
            old[0]+=count;old[1]+=total;old[2]=max(old[2],maximum)
    overlap=sum(any(item['start_ns']<=end and item['end_ns']>=start for start,end in windows)
                for item in timings if item['kind']=='slow_phase')
    return dict(run=str(directory),camera_drops=drops,
                timeout_events=sum(e['kind']=='stage_timeout' for e in watches),
                captures=sum(e['kind']=='capture_begin' for e in watches),
                failed_captures=sum(e['kind'] in ('capture_timeout','capture_cancelled') or
                                    (e['kind']=='capture_end' and (e['returncode']!=0 or not e['has_frames'])) for e in watches),
                slow_phases_overlapping_debugger=overlap,
                phases={k:dict(count=v[0],mean_ms=v[1]/max(v[0],1)/1e6,max_ms=v[2]/1e6) for k,v in totals.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+',type=Path)
    args=parser.parse_args()
    for directory in args.runs:
        print(json.dumps(summarize(directory),ensure_ascii=False,indent=2))
