import numpy as np
from purchases import summarize


def test_paired():
    a=np.full((3,4,2,2),[.25,4.])
    a[:,:,0]+=np.array([.125,-1.])
    summary=summarize([a,a],['mix_gain_coverage','mix_random'],'mix_gain_coverage')
    other=summary['mix_random']
    assert other['accuracy']==.25 and other['low_accuracy']==.125 and other['high_missing']==-1.
    assert other['groups']==6 and other['draws']==24
    assert summarize([a[:1]],['a','b'],'a')['b']['low_accuracy']==''
