"""One row per experiment and dataset with the highest-scoring comparison."""
import pandas as pd
from statistics_many import PRIMARY

rows=[]
for stage in ('main5','main10','main20','main30','main50','hard20','dino20','prior20'):
    report=pd.read_csv(stage+'_report.csv')
    for (config,d),cell in report.groupby(['config','domain'],sort=False):
        a=cell[cell.method==PRIMARY].iloc[0]
        controls=cell[cell.comparator==1]
        top=controls.loc[controls.accuracy.idxmax()]
        simple=controls[~controls.method.str.contains('_|lift')]
        classic=simple.loc[simple.accuracy.idxmax()]
        row={key:a[key] for key in ('stage','config','domain','k','budget','groups','draws','mean_r',
                                      'ceiling','accuracy','detection','correct_name','false_alarm','known_accuracy')}
        rows.append(dict(**row,top=top.method,top_accuracy=top.accuracy,gain=top.gain_accuracy,
                         low=top.low_accuracy,high=top.high_accuracy,classic=classic.method,
                         classic_accuracy=classic.accuracy,controls=len(controls),
                         positive_intervals=(controls.low_accuracy>0).sum() if pd.notna(top.low_accuracy) else None))
pd.DataFrame(rows).to_csv('overview.csv',index=False,float_format='%.9f')
