from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

parser = argparse.ArgumentParser()
parser.add_argument('--results', type=Path, default=Path('results'))
parser.add_argument('--output', type=Path, default=Path('figures'))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
r = pd.read_csv(args.results / 'experiment_results.csv')
h = pd.read_csv(args.results / 'lr_convergence.csv')
assert len(r) == 132 and r.instance_id.nunique() == 19
assert not r.duplicated(['instance_id','method']).any()
s = r[r.experiment == 'scalability']
a = s.pivot(index=['n','instance_id'], columns='method', values='objective')
quality = (100 * (a[['AGE','LEN','WSPT','LR']].div(a['TI-MIP'], axis=0)-1)).groupby(level=0).mean()
runtime = s.groupby(['n','method']).runtime.mean().unstack()
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors = ['#333333','#D55E00','#0072B2','#009E73']
markers = ['o','s','^','D']
def finish(fig, name):
    fig.tight_layout(pad=.6)
    fig.savefig(args.output / (name+'.pdf'), bbox_inches='tight', pad_inches=.04)
    plt.close(fig)
def size_axis(ax):
    ax.set_xscale('log'); ax.set_xticks(quality.index); ax.xaxis.set_major_formatter(ScalarFormatter()); ax.set_xlabel('Number of buildings'); ax.grid(axis='y', alpha=.22)
fig,ax=plt.subplots(figsize=(5.7,2.35))
for j,method in enumerate(quality.columns):
    ax.plot(quality.index,quality[method],label=method,color=colors[j],marker=markers[j],lw=1.5,ms=4,linestyle=['-','--','-.',':'][j])
size_axis(ax); ax.set_ylabel('Objective deviation (%)'); ax.set_ylim(bottom=-1); ax.legend(ncol=4,loc='upper right',frameon=False,fontsize=9)
finish(fig,'solution_quality')
fig,ax=plt.subplots(figsize=(5.7,2.35))
for j,method in enumerate(['TI-MIP','PS-MIP','LR']):
    v=runtime[method].dropna(); ax.plot(v.index,v,label=method,color=colors[j+1],marker=markers[j],lw=1.5,ms=4)
size_axis(ax); ax.set_yscale('log'); ax.set_ylabel('Total runtime (s)'); ax.axhline(300,color='.5',ls=':',lw=1); ax.text(310,300,'300 s solver limit',ha='right',va='bottom',fontsize=8); ax.legend(frameon=False,loc='center right',fontsize=9)
finish(fig,'runtime_comparison')
fig,axs=plt.subplots(1,2,figsize=(6.2,2.35),sharey=True)
for ax,instance,title in zip(axs,['scale_n20_s103','scale_n314_full'],['(a) 20 buildings, seed 103','(b) 314 buildings, full portfolio']):
    d=h[h.instance_id==instance].sort_values('iteration'); ref=r.loc[(r.instance_id==instance)&(r.method=='TI-LP'),'objective'].iloc[0]
    assert not d.empty
    for col,label,c,ls in [('upper_bound','Best UB',colors[1],'-'),('lower_bound','Best LB',colors[2],'--')]:
        ax.step(d.iteration,100*(d[col]/ref-1),where='post',label=label,color=c,ls=ls,lw=1.4)
    ax.axhline(0,color='.45',ls=':',lw=1,label='TI-LP'); ax.set_title(title,fontsize=10); ax.set_xlabel('Iteration'); ax.grid(axis='y',alpha=.2); ax.set_xscale('log')
axs[0].set_ylabel('Deviation from TI-LP (%)'); axs[1].legend(frameon=False,fontsize=8,loc='lower right')
finish(fig,'lr_convergence')
