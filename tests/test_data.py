import numpy as np
import pandas as pd
import pytest

from automl.data import clean, describe, example, read_csv


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"\xff\xfeht",
        b"a,b\n",
        b"key,key\n2,3",
        b"value,\n1,2",
        b"a,b\n1,2,3",
        b'a,b\n"x,2',
        b"a,b\n1,inf",
        b"a,b\n4",
        b"a\x00,b\n1,2",
    ],
)
def test_invalid_csv(raw):
    with pytest.raises(ValueError):
        read_csv(raw)


def test_utf8_bom_quoted_commas_literal_na_and_comments():
    raw = '\ufeff材料,station,value\n"鋼, A",NA,1.5\nB,#3,\n'
    frame = read_csv(raw.encode())
    assert list(frame.columns) == ["材料", "station", "value"]
    assert frame.iloc[0].tolist() == ["鋼, A", "NA", 1.5]
    assert pd.isna(frame.iloc[1, 2])
    assert describe(frame)["Missing"].tolist() == [0, 0, 1]


def test_cleaning_is_reversible_and_excludes_before_deduplication():
    source = pd.DataFrame({"id": [1, 2, 3], "a": [1, 1, 3], "b": [0, 0, np.nan]})
    copy = source.copy()
    trimmed = clean(source, drop=("id",), missing="Drop rows", deduplicate=True)
    assert trimmed.shape == (1, 2)
    assert list(clean(source, missing="Drop columns")) == ["id", "a"]
    pd.testing.assert_frame_equal(copy, source)
    with pytest.raises(ValueError, match="removed all"):
        clean(source, drop=source.columns)


def test_sample_hides_other_ground_truths():
    inputs = list(example("Clustering"))
    assert len(inputs) == 6
    assert list(example("Classification")) == [*inputs, "inspection"]
    assert list(example("Regression")) == [*inputs, "roughness_um"]
