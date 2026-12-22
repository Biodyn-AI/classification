import numpy as np
import pytest


def task(r,known,k=5):
    """Two competitors, the second fails to detect absent classes."""
    r=np.asarray(r)
    scores=np.zeros((*r.shape,2,5))
    scores[...,0,4]=known
    scores[...,1,4]=.3
    scores[...,0,1]=.5*(r>0)
    scores[...,0,2]=scores[...,0,1]/r.clip(1)
    scores[...,0]=((k-r[...,None])*scores[...,4]+r[...,None]*scores[...,2])/k
    return scores


def test_conditional_pairing(tmp_path):
    from statistics_many import rows_for
    from analyze import estimates,effect
    # In the first domain one group has no eligible draws. In the second,
    # more groups and more eligible draws must not increase its weight.
    r=np.array([[0,0],[1,1],[2,0]])
    s=np.array([[3,2],[1,4],[1,2],[0,2]])
    a=task(r,[[.6,.6],[.4,.4],[.8,.4]])
    b=task(s,[[.4,.8],[.9,.2],[.7,.1],[.3,.8]])
    path=tmp_path/'main5.npz'
    np.savez(path,names=['wide_mix+0.1','wide_six+0.1'],configs=['double'],
             domains=['adversarial','products'],adversarial=a[:,:,None],products=b[:,:,None],
             adversarial_missing=r[:,:,None],products_missing=s[:,:,None])
    rows={(v['domain'],v['method']):v for v in rows_for(path)}
    pooled=rows['pooled','wide_six+0.1']
    assert pooled['groups']==7 and pooled['draws']==10 and pooled['budget']==10
    assert pooled['mean_r']==pytest.approx((4/3+15/7)/2)
    assert pooled['ceiling']==pytest.approx(1-(pooled['mean_r']-1)/5)
    assert pooled['comparator'] and not rows['pooled','wide_mix+0.1']['comparator']
    assert rows['sensitivity','wide_six+0.1']['accuracy']==rows['products','wide_six+0.1']['accuracy']
    for i,metric in enumerate(('accuracy','detection','correct_name','false_alarm','known_accuracy')):
        expected=effect([estimates(a[...,i],r>0),estimates(b[...,i],s>0)],0,1)
        for key in ('gain','low','high'):
            assert pooled[key+'_'+metric]==pytest.approx(expected[key])


def test_complete_single_cluster(tmp_path):
    from statistics_many import rows_for
    r=np.zeros((1,2),int)
    path=tmp_path/'dino20.npz'
    np.savez(path,names=['wide_mix+0.1','eol'],configs=['five_pool'],domains=['mini'],
             mini=task(r,.65,20)[:,:,None],mini_missing=r[:,:,None])
    row=next(row for row in rows_for(path) if row['method']=='eol')
    assert row['budget']==100 and row['groups']==1 and row['ceiling']==1
    assert row['detection']==row['gain_correct_name']==row['low_accuracy']==row['high_accuracy']==''
    assert row['gain_accuracy']==pytest.approx(.35)


def test_checks_exchangeability(tmp_path):
    from statistics_many import rows_for
    r=np.full((2,2),2)
    scores=task(r,.6)
    scores[...,0,1]=.7
    path=tmp_path/'main5.npz'
    np.savez(path,names=['wide_mix+0.1','lift'],configs=['random'],domains=['products'],
             products=scores[:,:,None],products_missing=r[:,:,None])
    with pytest.raises(AssertionError):
        list(rows_for(path))
