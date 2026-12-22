"""Vector figures sourced only from the archived statistics."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from budgets import missing_risk,finite_risk

plt.rcParams.update({'font.size':9,'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
                     'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.linewidth':.7,'axes.edgecolor':'#465460','xtick.labelsize':8,'ytick.labelsize':8,
                     'legend.fontsize':8,'lines.linewidth':1.5,'axes.labelpad':4,'legend.frameon':False})
blue='#005773'
rust='#a7350b'
gray='#444444'
width=119/25.4
out=Path('figures')
out.mkdir(exist_ok=True)


def save(fig,index):
    for ext in ['pdf','eps']:
        fig.savefig(out/f'Fig{index}.{ext}',dpi=600,facecolor='white')
    plt.close(fig)


def oracle():
    fig,ax=plt.subplots(figsize=(width,2.60))
    fig.subplots_adjust(left=.145,right=.974,bottom=.20,top=.964)
    b=np.arange(81)
    ax.plot(b,missing_risk(20,80)*100,color=blue,label='Independent draws')
    ax.plot(b,finite_risk([6]*20)[:81]*100,'--',color=rust,label='Balanced pool of 120')
    ax.plot(b,5*np.maximum(19-b,0),':',color=gray,lw=2,label='Oracle selection')
    ax.set(xlim=(0,80),ylim=(-1.5,100),xlabel='Number of labels',ylabel='Expected naming loss (%)')
    ax.grid(axis='y',color='#dfe3e6',lw=.55)
    ax.legend(loc='upper right',handlelength=2.6)
    save(fig,1)


def components():
    frame=pd.read_csv('components.csv')
    frame=frame[(frame.k==frame.b)&(frame.k>=10)]
    fig,ax=plt.subplots(figsize=(width,2.55))
    fig.subplots_adjust(left=.15,right=.98,bottom=.22,top=.84)
    x=np.arange(len(frame))
    ax.bar(x,100*frame.represented,color=blue,width=.55,label='Represented classes')
    ax.bar(x,100*frame.missing,bottom=100*frame.represented,color=rust,width=.55,hatch='///',
           edgecolor='white',linewidth=0,label='Missing classes')
    ax.errorbar(x,100*frame.total,yerr=100*(frame.total-frame.total_low),color=gray,fmt='none',lw=1,capsize=3)
    ax.set(xticks=x,xticklabels=frame.k.tolist(),ylim=(0,2),xlabel='Number of classes and labels',ylabel='Accuracy gain (points)')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dfe3e6',lw=.6)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,columnspacing=1.5)
    save(fig,2)


def budgets():
    frame=pd.read_csv('allocation.csv')
    order=['main20','hard20','prior20']
    fig,ax=plt.subplots(figsize=(width,2.45))
    fig.subplots_adjust(left=.29,right=.985,bottom=.23,top=.80)
    for i,(b,symbol,color) in enumerate([(25,'o',blue),(30,'s',rust)]):
        cell=frame[(frame.b==b)&(frame.random_b==40)].set_index('stage').loc[order]
        ax.errorbar(100*cell.gain,np.arange(3)+.21*(i-.5),xerr=100*(cell.gain_high-cell.gain),
                    fmt=symbol,markersize=4,color=color,capsize=3,lw=1.2,label=f'{b} selected')
    ax.set(yticks=np.arange(3),yticklabels=['Five datasets','Similar classes','Earlier datasets'],
           ylim=(2.51,-.5),xlim=(-1.4,4.7),xlabel='Gain over 40 random labels (points)')
    ax.axvline(0,color=gray,lw=.8)
    ax.grid(axis='x',color='#dfe3e6',lw=.5)
    ax.legend(loc='lower center',bbox_to_anchor=(.47,1),ncol=2)
    save(fig,3)


if __name__=='__main__':
    oracle()
    components()
    budgets()
