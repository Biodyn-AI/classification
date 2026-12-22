"""Small CPU-only checks for the many-way evaluation splits."""
import numpy as np


def test_keep_supplied_partition_and_remove_clashes():
    from vision_data import partition
    labels=np.repeat([21,5,11],40)
    test=np.tile(np.arange(40)>=25,3)
    x=np.arange(len(labels),dtype='float16')[:,None]
    x[32]=x[3]             # duplicate on both sides
    x[41]=x[8]             # duplicate across classes
    x[68]=x[70]            # duplicate within query split
    x[105:]=x[105]         # force the last class below the query minimum
    ids,y,held=partition('nabirds',x,labels,test)
    assert np.array_equal(test[ids],held)
    assert np.array_equal(np.bincount(y[~held]),[24,23])
    assert np.array_equal(np.bincount(y[held]),[14,14])
    assert not {32,3,41,8}.intersection(ids)
    assert len(set(x[ids,0]))==len(ids)
    np.testing.assert_array_equal(labels[ids],np.array([5,21])[y])


def test_held_out_after_deduplication():
    from vision_data import partition
    labels=np.repeat([6,3,2],[25,24,40])
    x=np.arange(len(labels),dtype='float16')[:,None]
    ids,y,test=partition('adversarial',x,labels,None)
    assert np.array_equal(np.bincount(y[test]),[16,10])
    assert np.array_equal(np.bincount(y[~test]),[24,15])
    assert not set(ids[test]).intersection(ids[~test])
    assert np.array_equal(ids,partition('adversarial',x,labels,None)[0])


def test_tiny_subset_and_file_count():
    from vision_data import subset,SOURCES
    y=np.repeat(np.arange(4),100)
    for count in (80,40):
        ids=subset(y,count)
        assert np.all(np.diff(ids)>0)
        np.testing.assert_array_equal(np.bincount(y[ids]),[count]*4)
    assert sum(len(files) for _,_,files in SOURCES.values())==18
