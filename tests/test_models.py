from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from selfhealing.data.contracts import validate_bike
from selfhealing.data.split import temporal_split
from selfhealing.models.features import add_lags
from selfhealing.models.train import select_and_evaluate
from test_data import make_bike

CONFIG = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))


def make_demand(days: int = 40) -> pd.DataFrame:
    frame = make_bike(days)
    cnt = 20 + 5 * frame["hr"]
    return validate_bike(frame.assign(casual=0, registered=cnt, cnt=cnt))


def test_lags_match_by_timestamp_even_with_missing_hours():
    frame = make_demand(3).assign(cnt=lambda f: range(len(f)))
    result = add_lags(frame.drop(index=5).reset_index(drop=True))
    by_time = result.set_index("timestamp")["lag_24h"]

    assert by_time.loc["2012-01-02 06:00"] == 6
    assert np.isnan(by_time.loc["2012-01-02 05:00"])


def test_future_rows_do_not_change_past_features():
    frame = make_demand(12)
    changed = frame.copy()
    changed.loc[changed.index[200:], "cnt"] = 9999

    pd.testing.assert_frame_equal(
        add_lags(frame).iloc[:200][["lag_24h", "lag_168h"]],
        add_lags(changed).iloc[:200][["lag_24h", "lag_168h"]],
    )


def test_selection_does_not_look_at_test():
    split = {"train_end": "2012-01-20", "valid_end": "2012-01-30", "test_end": "2012-02-05"}
    blocks = temporal_split(add_lags(make_demand()), **split)
    first = select_and_evaluate(blocks, CONFIG)
    blocks["test"] = blocks["test"].assign(cnt=0)
    second = select_and_evaluate(blocks, CONFIG)

    assert first["champion"] == second["champion"]
    assert first["comparison"] == second["comparison"]
