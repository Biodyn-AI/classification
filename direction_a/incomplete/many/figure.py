"""Reproduce the two paired comparisons in the report from their CSV files."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

main=pd.read_csv('overview.csv')
main=main[(main.domain=='pooled') & main.stage.str.startswith('main')]
budget=pd.read_csv('savings.csv')
budget=budget[(budget.domain=='pooled') & (budget.primary=='random_40')]
ink='#172c44'
muted='#465f76'
blue='#006f89'
gold='#b54818'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':muted,'ytick.color':ink,'axes.spines.top':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'axes.spines.right':False})
fig,(a,b)=plt.subplots(1,2,figsize=(12.2,5.1))
fig.subplots_adjust(left=.085,right=.97,bottom=.22,top=.75,wspace=.50)
fig.text(.04,.91,'Where the accuracy gains come from',fontsize=20,weight='bold')
for ax,title,sub,labels in [
    (a,'Changing the classifier','Gain over the strongest comparison',['5','10','20','30','50']),
    (b,'Choosing labels in 20-class tasks','Gain over 40 random labels',['Five new sets','Similar classes','Four earlier sets'])]:
    ax.text(0,1.15,title,transform=ax.transAxes,size=14,weight='bold')
    ax.text(0,1.05,sub,transform=ax.transAxes,color=muted)
    ax.axvline(0,color='#869aa8',lw=1)
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.5,-.5)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e5ebee')
    ax.tick_params(length=0,pad=7)
    ax.set_xlabel('Accuracy difference in percentage points',labelpad=7)
for j,(color,cfg,tag) in enumerate([(blue,'random','K random labels'),(gold,'double','2K random labels')]):
    block=main[main.config==cfg]
    y=np.arange(5)+.28*(j-.5)
    a.errorbar(100*block.gain,y,xerr=100*(block.high-block.gain),fmt='o',ms=6,color=color,capsize=3,label=tag)
    block=budget[budget.method==('mix_25' if j==0 else 'mix_30')].set_index('stage').loc[['main20','hard20','prior20']]
    b.errorbar(-100*block.gain_accuracy,np.arange(3)+.21*(j-.5),
               xerr=100*(block.high_accuracy-block.gain_accuracy),fmt='o',ms=6,color=color,capsize=3,
               label=('25 selected' if j==0 else '30 selected'))
a.set_ylabel('Class count K',labelpad=8)
a.set_xlim(-1.1,2.4)
b.set_xlim(-1.4,4.7)
for ax in (a,b):
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2,frameon=False,fontsize=10)
fig.text(.04,.018,'Bars show paired 95% intervals. The classifier test requires missing classes. The label selection test includes every draw.',fontsize=10,color=muted)
fig.savefig('effects.png',dpi=150)
