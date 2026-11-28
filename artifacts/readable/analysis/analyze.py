"""Read existing logs only; no GPU/server/replay execution. Units are explicit."""
import collections,csv,json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/overnight-gpu0-20261127-09'
OUT=Path(__file__).resolve().parent

def pct(values,p):
    if not values:return None
    a=sorted(values); x=(len(a)-1)*p;lo=int(x);hi=math.ceil(x)
    return a[lo]+(a[hi]-a[lo])*(x-lo)

def dist(values):
    return {'n':len(values),'p50':pct(values,.5),'p95':pct(values,.95),'max':max(values) if values else None}

def read_events(folder):
    counts=collections.Counter();high={};last={};promotions=[];initial={};finals={}
    steps=[];decode_steps=[];prefill_steps=[];ratio_steps=[];no_progress_steps=[]
    no_progress_calls=0;call_count=0;physical_prompt=0;repeat_prompt=0;loads=stores=0;empty_ms=0;call_ms=0;repeated_call_ms=0;inferred_boosts=0
    for line in (folder/'events.jsonl').open():
        r=json.loads(line);kind=r['event'];counts[kind]+=1
        if kind=='arrive':initial[r['request_id']]=r
        elif kind=='kv_transfer':loads+=r['load_jobs'];stores+=r['store_jobs']
        elif kind=='boost':promotions.append(r)
        elif kind=='finish':finals[r['request_id']]=r
        elif kind=='step':
            calls=r['calls'];t=r['elapsed_ms']
            if not calls:empty_ms+=t;continue
            steps.append(t);all_stale=True;all_decode=True;has_prefill=False
            for c in calls:
                rid=c['request_id'];prior=high.get(rid,(0,0));new=(c['prompt_end'],c['output_end'])
                advance=new>prior
                if advance:all_stale=False
                else:no_progress_calls+=1;repeated_call_ms+=t
                call_count+=1;call_ms+=t
                work=max(0,c['prompt_end']-c['prompt_start']);physical_prompt+=work
                repeat_prompt+=max(0,min(c['prompt_end'],prior[0])-c['prompt_start'])
                if work:has_prefill=True
                if work or c['output_end']<=c['output_start']:all_decode=False
                old=last.get(rid)
                if old and c['level']<old['level']:inferred_boosts+=1
                last[rid]=c;high[rid]=max(prior,new)
            if all_stale:no_progress_steps.append(t)
            if all_decode:decode_steps.append(t)
            if has_prefill:prefill_steps.append(t)
    native_total=sum(c['num_preemptions'] for c in last.values())
    return {'events':dict(counts),'policy_preemptions':counts['preempt'],
            'preemptions_seen_in_request_counters':native_total,
            'load_jobs':loads,'store_jobs':stores,
            'physical_prompt_tokens_from_event_deltas':physical_prompt,
            'recomputed_prompt_tokens_below_previous_frontier':repeat_prompt,
            'scheduled_call_steps':call_count,'no_progress_call_steps':no_progress_calls,
            'execution_windows_ms':sum(steps),'empty_windows_ms':empty_ms,
            'all_calls_no_progress_window_count':len(no_progress_steps),
            'all_calls_no_progress_window_ms':sum(no_progress_steps),
            'call_execution_ms_sum':call_ms,'no_progress_call_execution_ms_sum':repeated_call_ms,
            'execution_window_ms_distribution':dist(steps),
            'decode_only_window_ms_distribution':dist(decode_steps),
            'prefill_containing_window_ms_distribution':dist(prefill_steps),
            'inferred_boosts_from_level_decreases':inferred_boosts,
            'explicit_boosts':len(promotions),
            'boost_ratio_distribution':dist([p['ratio'] for p in promotions]),
            'top_preempted_calls':sorted([{'session_id':c['session_id'],'round_idx':c['round_idx'],
               'preemptions':c['num_preemptions'],'service_seconds':c['service_ms']/1000}
               for c in last.values()],key=lambda c:c['preemptions'],reverse=True)[:5]}

report={'input':str(BASE),'methods':{
 'recomputed_prompt_tokens':'Sum overlap of each executed prompt interval with the same request\'s previously observed highest prompt position; excludes recomputed output-history tokens not exposed by these event fields.',
 'no_progress_window':'A nonempty model execution window in which every scheduled call fails to exceed its previous logical (prompt, output) frontier. This is an observed execution-window subset, not a causal wall-time attribution.',
 'clock':'engine_step_wall_ms includes executor IPC and host overhead; not pure CUDA kernel time.',
 'call_ms':'Each call receives the full batch window. Summing call milliseconds overlaps across calls and is not GPU wall time.',
 'inferred_boosts':'Count decreases of level across consecutive executed observations of a request; lower bound because boosts followed by large demotions may be invisible.',
 'limitations':'One full run per policy; policy and cache/batch-dependent generated token contents can differ. No ablation isolates individual overhead contributions.'},'policies':{}}
for policy in ['fcfs','mlfq','plas','request_srpt','session_srpt']:
    p=BASE/policy;m=json.loads((p/'metrics.json').read_text());s=read_events(p)
    rows=[json.loads(l) for l in (p/'replay.jsonl').open()]
    s['metrics']={'wall_minutes':m['run_duration_seconds']/60,
       'jct_mean_minutes':m['sessions']['jct_from_release_ms']['mean']/60000,
       'jct_p50_minutes':m['sessions']['jct_from_release_ms']['p50']/60000,
       'jct_p95_minutes':m['sessions']['jct_from_release_ms']['p95']/60000,
       'ttft_p50_seconds':m['requests']['ttft_ms']['p50']/1000,
       'tpot_p50_ms':m['requests']['tpot_ms']['p50'],
       'output_tokens':sum(r['output_len_actual'] for r in rows),
       'output_tokens_per_second':m['throughput']['output_tokens_per_second'],
       'api_cached_prompt_tokens':sum(r.get('server_cached_prompt_tokens',0) or 0 for r in rows),
       'total_prompt_tokens':sum(r['prompt_len'] for r in rows),
       'jain_inverse_slowdown':m['sessions']['jain_fairness_inverse_slowdown'],
       'by_depth':m['by_depth']}
    intervals=sorted((r['post_timestamp'],r['complete_timestamp']) for r in rows)
    a,b=intervals[0];covered=0.0
    for x,y in intervals[1:]:
        if x>b:covered+=b-a;a,b=x,y
        else:b=max(b,y)
    covered+=b-a
    s['average_calls_per_nonempty_model_step']=s['scheduled_call_steps']/s['execution_window_ms_distribution']['n']
    s['request_intervals_union_seconds']=covered
    wall=s['metrics']['wall_minutes']*60
    s['no_outstanding_request_seconds_approx']=wall-covered
    s['outside_measured_execution_windows_seconds']=wall-(s['execution_windows_ms']+s['empty_windows_ms'])/1000
    s['outside_measured_windows_with_request_outstanding_seconds_approx']=covered-(s['execution_windows_ms']+s['empty_windows_ms'])/1000
    report['policies'][policy]=s
    print(policy,{k:s[k] for k in ['policy_preemptions','load_jobs','recomputed_prompt_tokens_below_previous_frontier','all_calls_no_progress_window_ms','explicit_boosts']},flush=True)
old=ROOT/'results/overnight-gpu0-20261126-08/plas'
report['old_plas_partial']=read_events(old)
profile=json.loads((BASE/'isolated.profile.json').read_text());prefills=[];decode=[]
for r in profile['rounds']:
    ps=[s['elapsed_ms'] for s in r['segments'] if s['prompt_end']>s['prompt_start']]
    prefills.append((sum(ps),r['session_id'],r['round_idx']))
    decode.extend(s['elapsed_ms'] for s in r['segments'] if s['prompt_end']==s['prompt_start'])
report['profiling']={'longest_prefill_ms_and_call':max(prefills),'decode_window_ms_distribution':dist(decode),
 'scheduler_config':json.loads((BASE/'scheduler.json').read_text())}
by={}
for policy in report['policies']:
    with (BASE/policy/'sessions.csv').open() as f:
        by[policy]={r['session_id']:r for r in csv.DictReader(f)}
report['session_pairwise_vs_fcfs']={policy:{
    'sessions_faster_than_fcfs':sum(float(r['jct_from_release_ms'])<float(by['fcfs'][sid]['jct_from_release_ms']) for sid,r in data.items()),
    'sessions_slower_than_fcfs':sum(float(r['jct_from_release_ms'])>float(by['fcfs'][sid]['jct_from_release_ms']) for sid,r in data.items())}
    for policy,data in by.items() if policy!='fcfs'}
(OUT/'evidence.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
rows=[]
for k,s in report['policies'].items():
    rows.append({'policy':k,**{key:v for key,v in s['metrics'].items() if key!='by_depth'},
       **{key:s[key] for key in ['policy_preemptions','load_jobs','store_jobs','physical_prompt_tokens_from_event_deltas','recomputed_prompt_tokens_below_previous_frontier','all_calls_no_progress_window_ms','explicit_boosts','average_calls_per_nonempty_model_step','no_outstanding_request_seconds_approx','outside_measured_execution_windows_seconds']}})
with (OUT/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('wrote',OUT/'evidence.json',flush=True)
