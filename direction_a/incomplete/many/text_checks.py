"""Small synthetic checks, no remote access or models."""
import numpy as np


def test_exact_label_sets():
    from text_data import label
    assert label('products',[3,1,3])==label('products',[1,3])==(1,3)
    assert label('products',[3])!=(1,3)
    assert label('products',[]) is None
    assert label('patents','B41J')=='B41J'
    assert label('patents','') is None


def test_split_and_ambiguous_titles():
    from text_data import sample
    rows=[(f'{k} example {i}',k,i>=80) for k in range(3) for i in range(130)]
    # One cross-split duplicate, one contradictory label, and one rare class.
    rows.extend([(' 0  EXAMPLE  1 ',0,True),('1 EXAMPLE 3',0,False),('rare',5,False)])
    text,y,test=sample(rows)
    assert '0 example 1' not in text and '1 example 3' not in text and 'rare' not in text
    assert len(set(text))==300
    assert np.array_equal(np.bincount(y[test]),[40]*3)
    assert np.array_equal(np.bincount(y[~test]),[60]*3)
    assert all(int(s.split()[-1])>=80 if held else int(s.split()[-1])<80 for s,held in zip(text,test))
    assert text==sample(rows)[0]
