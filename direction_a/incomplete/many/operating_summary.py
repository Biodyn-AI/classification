"""Average matched operating points over draws and then equally across domains."""
import numpy as np
import pandas as pd

rows=pd.read_csv('operating.csv')
columns=list(rows.columns[5:])
def aggregate(block):
    return pd.Series(np.average(block[columns],weights=block.draws,axis=0),index=columns)

by_domain=rows.groupby(['k','method','domain'])[columns+['draws']].apply(aggregate)
pooled=by_domain.groupby(['k','method']).mean()
pooled.to_csv('operating_summary.csv',float_format='%.9f')
print((100*pooled).round(2).to_string())
