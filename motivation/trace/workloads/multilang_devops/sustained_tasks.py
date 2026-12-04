"""New repair fixtures using the same build systems as the initial engineering corpus."""
import itertools
import json
import os
import sys
from collections import Counter
from pathlib import Path
import extra_60_tasks as fixture
import record_multilang_devops as recorder

# Each case has a broken implementation, the specification and a controller-side
# oracle. Only fixed test vectors, not the oracle, are placed in the workspace.
cases = {
    'cpp': [
        ('inversion_count','Count all unordered-by-value pairs i<j with x[i]>x[j].',lambda v:sum(a>b for a,b in itertools.combinations(v,2))),
        ('reset_peak','Return the maximum prefix sum including the empty prefix.',lambda v:max(itertools.accumulate(v,initial=0))),
        ('adjacent_spike','Return the greatest absolute change between consecutive readings, or zero.',lambda v:max((abs(a-b) for a,b in zip(v,v[1:])),default=0)),
        ('drawdown','Return the largest decrease from any earlier value to a later value, or zero.',lambda v:max([0]+[a-b for a,b in itertools.combinations(v,2)])),
        ('gap_mex','Find the smallest nonnegative integer missing from the vector.',lambda v:next(i for i in range(len(v)+1) if i not in v)),
        ('near_duplicate','Return the smallest index distance between two equal elements, or -1.',lambda v:min((j-i for i in range(len(v)) for j in range(i+1,len(v)) if v[i]==v[j]),default=-1)),
        ('local_turns','Count strict local maxima, excluding endpoints.',lambda v:sum(a<b>c for a,b,c in zip(v,v[1:],v[2:]))),
        ('integer_h_index','Return the largest h such that at least h entries are >=h.',lambda v:max(i for i in range(len(v)+1) if sum(a>=i for a in v)>=i))],
    'go': [
        ('odd_requests','Count distinct IDs whose occurrence count is odd.',lambda v:sum(n%2 for n in Counter(v).values())),
        ('first_repeat','Return the index of the first observation already seen, or -1.',lambda v:next((i for i,a in enumerate(v) if a in v[:i]),-1)),
        ('reset_counter','Sum counter increases. Treat a decrease as a reset; normalized samples are max(0,x); exclude initial sample.',lambda v:sum(b-a if b>=a else b for a,b in zip([max(0,x) for x in v],[max(0,x) for x in v[1:]]))),
        ('busy_span','Length of longest contiguous positive run.',lambda v:max((len(list(g)) for k,g in itertools.groupby(v,lambda a:a>0) if k),default=0)),
        ('first_single','Return the first value occurring exactly once, or -1.',lambda v:next((a for a in v if v.count(a)==1),-1)),
        ('batch_boundaries','Count nonempty batches separated by zero-valued delimiters.',lambda v:sum(k for k,g in itertools.groupby(v,lambda a:a!=0))),
        ('min_replicas','Return minimum count of largest positive entries needed to reach 10 in total, or -1.',lambda v:next((i for i,s in enumerate(itertools.accumulate(sorted((a for a in v if a>0),reverse=True)),1) if s>=10),-1)),
        ('earliest_majority','Return any strict majority value or -1.',lambda v:next((a for a in v if v.count(a)>len(v)//2),-1))],
    'rust': [
        ('checksum_mod','Return the weighted sum of values times their one-based indices modulo 97, in [0,96].',lambda v:sum(i*a for i,a in enumerate(v,1))%97),
        ('stable_rank','Return the zero-based sorted rank of the first entry using lower-bound ties, or -1.',lambda v:sum(a<v[0] for a in v) if v else -1),
        ('pair_balance','Count index pairs whose values sum to zero.',lambda v:sum(a+b==0 for a,b in itertools.combinations(v,2))),
        ('clipped_sum','Clamp each observation to [-2,5] before summing.',lambda v:sum(min(5,max(-2,a)) for a in v)),
        ('outside_median','Return sum of absolute distances from the lower median, or zero.',lambda v:sum(abs(a-sorted(v)[(len(v)-1)//2]) for a in v)),
        ('balanced_split','Count split positions with two nonempty halves of equal sum.',lambda v:sum(2*sum(v[:i])==sum(v) for i in range(1,len(v)))),
        ('prefix_zero','Count nonempty prefixes whose sum is zero.',lambda v:sum(s==0 for s in itertools.accumulate(v))),
        ('distinct_steps','Count distinct signed differences between consecutive samples.',lambda v:len(set(b-a for a,b in zip(v,v[1:]))))],
    'node': [
        ('event_streak','Length of the longest consecutive run of equal event IDs.',lambda v:max((len(list(g)) for _,g in itertools.groupby(v)),default=0)),
        ('first_crossing','Return the zero-based first index at which cumulative sum is >=5, or -1.',lambda v:next((i for i,s in enumerate(itertools.accumulate(v)) if s>=5),-1)),
        ('triplet_windows','Count length-three sliding windows whose total exceeds five.',lambda v:sum(sum(v[i:i+3])>5 for i in range(len(v)-2))),
        ('timestamp_rollbacks','Count adjacent descending timestamp transitions.',lambda v:sum(b<a for a,b in zip(v,v[1:]))),
        ('peak_ties','Count occurrences of the maximum reading; empty input returns zero.',lambda v:v.count(max(v)) if v else 0),
        ('sample_spread','Return max minus min; empty input returns zero.',lambda v:max(v)-min(v) if v else 0),
        ('repeat_excess','Count occurrences after the first for each distinct event ID.',lambda v:len(v)-len(set(v))),
        ('pair_distance','Return the sum of absolute differences for all index pairs i<j.',lambda v:sum(abs(a-b) for a,b in itertools.combinations(v,2)))],
}
vectors=[[],[0],[3,3,3,1],[4,0,-4,2,2,0,6],[7,-3,8,0,2,-2,1,0],[-4,-1,-8],[2,0,1,0,2,5,5,5]]
stage={'cpp':fixture.stage_cpp_extra,'go':fixture.stage_go_extra,'rust':fixture.stage_rust_extra,'node':fixture.stage_node_extra,'devops':fixture.stage_devops_extra}

def install():
    ids=[]
    for i in range(8):
        for family,specs in cases.items():
            name,desc,oracle=specs[i]; tid=family+'_'+name
            checks=[(','.join(map(str,v)),oracle(v)) for v in vectors]
            if family=='cpp':
                fixture.CPP_EXTRA_SPECS[tid]=dict(tus=10+i%4,desc=desc,hdr='#pragma once\n#include <vector>\nint metric(std::vector<int> x);\n',src='#include "engine.hpp"\nint metric(std::vector<int> x) {return x.size();}\n',tst='#include "engine.hpp"\n#include <cassert>\nint main(){\n'+'\n'.join('assert(metric({'+v+'})=='+str(n)+');' for v,n in checks)+'\n}\n')
            elif family=='go':
                fixture.GO_EXTRA_SPECS[tid]=dict(pkgs=9+i%3,desc=desc,code='package core\nfunc Metric(x []int) int {return len(x)}\n',test='package core\nimport "testing"\nfunc TestCases(t *testing.T) {\n'+'\n'.join('if got:=Metric([]int{'+v+'}); got != '+str(n)+' {t.Errorf("got %d",got)}' for v,n in checks)+'\n}\n')
            elif family=='rust':
                fixture.RUST_EXTRA_SPECS[tid]=dict(crates=7+i%3,desc=desc,lib='pub fn metric(x: &[i32])->i32 {x.len() as i32}\n#[cfg(test)] mod tests {use super::*; #[test] fn cases(){\n'+'\n'.join(f'assert_eq!(metric(&[{v}]), {n});' for v,n in checks)+'\n}}\n')
            else:
                fixture.NODE_EXTRA_SPECS[tid]=dict(files=11+i%3,desc=desc,src='export function metric(x) {return x.length;}\n',tst="import test from 'node:test'; import assert from 'node:assert/strict'; import {metric} from '../src/app.mjs';\ntest('metric',()=>{\n"+'\n'.join(f'assert.equal(metric([{v}]),{n});' for v,n in checks)+'\n});\n')
            ids.append((tid,stage[family]))
        # Same incident-report pipeline, different anomaly, service and ownership data.
        cause=['WAL_GAP','TTL_STALE','REPLICA_SKEW','BUILD_BACKLOG','SHARD_SKEW','SLOW_CHECKPOINT','STALE_CATALOG','QUEUE_REDRIVE'][i]
        tid='devops_'+cause.lower()
        fixture.DEVOPS_EXTRA_CONFIGS[tid]=('svc-'+cause.lower(),cause,'zone-'+str(i+2),'oncall-'+str(i+7),33+i*3,2)
        ids.append((tid,stage['devops']))
    return ids

if __name__=='__main__':
    new=install()
    name=sys.argv[1]
    if (recorder.OUT_BASE/name).exists():raise FileExistsError(name)
    recorder.TASK_CATALOG=new
    sys.argv=[sys.argv[0],'--name',name,'--workers','8']
    recorder.main()
