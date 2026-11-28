"""Sum interval (not cumulative-to-date) KV metrics from existing server logs.

No serving process is launched. Job counts are cross-checked against the full
scheduler event totals. Interval logging can omit unflushed tail observations.
Transfer job durations can overlap and are not additive wall-time penalties.
"""
import collections,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
BASE=ROOT/'results/overnight-gpu0-20261127-09'
events=json.loads((OUT/'evidence.json').read_text())['policies']
result={'method':{
 'source':'server.log: KV Transfer metrics, vLLM KVConnectorLogging.log resets after each interval',
 'units':'payload GiB = bytes / 2**30; durations are summed operation seconds',
 'coverage':'logged histogram count / scheduler metadata job count; tail logs can be incomplete',
 'caveat':'copy durations may overlap model execution and each other; never add to recompute windows to claim a total wall penalty',
 'occupancy_caveat':'CPU_CACHE_USAGE_PERC excludes idle evictable retained blocks in this local CPUOffloadingManager; it is not total cache residency'},'policies':{}}
for policy in events:
 sums=collections.Counter();gauges=collections.defaultdict(list);n=0
 for line in (BASE/policy/'server.log').open():
  if 'KV Transfer metrics:' not in line:continue
  n+=1
  for name,value in re.findall(r'vllm:(kv_offload_[a-z_]+)=([0-9.eE+\-]+)',line):
   if name.endswith('_perc'):gauges[name].append(float(value))
   else:sums[name]+=float(value)
 result['policies'][policy]={
  'load_GiB':sums['kv_offload_load_bytes']/2**30,
  'store_GiB':sums['kv_offload_store_bytes']/2**30,
  'load_operation_seconds':sums['kv_offload_load_time'],
  'store_operation_seconds':sums['kv_offload_store_time'],
  'load_job_coverage':sums['kv_offload_load_size_count']/events[policy]['load_jobs'],
  'store_job_coverage':sums['kv_offload_store_size_count']/events[policy]['store_jobs'],
  'logged_interval_sums':dict(sums),'metric_lines':n,
  'max_gauges':{k:max(v) for k,v in gauges.items()}}
(OUT/'transfer-costs.json').write_text(json.dumps(result,indent=2))
for k,v in result['policies'].items():print(k,{a:b for a,b in v.items() if a not in ['logged_interval_sums','max_gauges']})
