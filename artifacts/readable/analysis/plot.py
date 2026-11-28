import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
s=json.loads((p/'evidence.json').read_text())['policies']
keys=list(s);labels=['FCFS','MLFQ','PLAS','Request\nSRPT','Session\nSRPT']
colors=['#6b7280','#dc8035','#2a8d86','#7773ba','#397ab4']
fig,axs=plt.subplots(2,2,figsize=(11,7.2),layout='constrained')
for ax in axs.flat:
 ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.18)
x=list(range(5))
for ax,field,title,unit in [
 (axs[0,0],'wall_minutes','Whole-workload completion time','minutes'),
 (axs[1,0],None,'Average scheduled calls per model step','calls / step'),
 (axs[1,1],None,'Repeated prompt computation observed in logs','million prompt tokens')]:
 if ax is axs[1,0]:values=[s[k]['average_calls_per_nonempty_model_step'] for k in keys]
 elif ax is axs[1,1]:values=[s[k]['recomputed_prompt_tokens_below_previous_frontier']/1e6 for k in keys]
 else:values=[s[k]['metrics'][field] for k in keys]
 ax.bar(x,values,color=colors,width=.65)
 for i,v in enumerate(values):ax.text(i,v+max(values)*.025,f'{v:.2f}',ha='center',fontsize=9)
 ax.set_xticks(x,labels);ax.set_ylabel(unit);ax.set_title(title,fontsize=11);ax.set_ylim(0,max(values)*1.2)
ax=axs[0,1]
a=[s[k]['metrics']['jct_mean_minutes'] for k in keys];b=[s[k]['metrics']['jct_p50_minutes'] for k in keys]
ax.bar([v-.18 for v in x],a,width=.34,label='Mean',color='#586e8a')
ax.bar([v+.18 for v in x],b,width=.34,label='Median',color='#9cb9ce')
ax.set_xticks(x,labels);ax.set_ylabel('minutes');ax.set_title('Session completion time: mean vs median',fontsize=11);ax.legend(frameon=False)
fig.suptitle('TraceLab replay: 32 sessions, 659 rounds, one GPU (one run per policy)',fontsize=13)
fig.savefig(p/'summary.png',dpi=180)
fig.savefig(p/'summary.pdf')
print(p/'summary.png')
