import json
import pandas as pd
import numpy as np
from src import config as C
from src.direct import design
from src.preprocessing import clean
from src.predict import Forecaster

def test_official_panel():
    assert json.loads(C.SOURCE_JSON.read_text())['is_synthetic'] is False
    data=pd.read_csv(C.CLEAN_CSV,parse_dates=['Date'])
    assert data.groupby(['City','Product']).size().eq(207).all()
    x=design(data)
    assert x.groupby(['City','Product']).size().eq(195).all()
    assert (x.month==(x.Date.dt.to_period('M')-2).astype(str)).all()

def test_future_changes_do_not_affect_past():
    data=pd.read_csv(C.CLEAN_CSV,parse_dates=['Date'])
    end=pd.Timestamp('2025-07-01')
    data.loc[data.Date==end,'Price']=np.nan
    past=clean(data[data.Date<=end])[0]
    data.loc[data.Date>end,'Price']=9999.
    full=clean(data)[0]
    pd.testing.assert_frame_equal(past,full[full.Date<=end].reset_index(drop=True))

def test_reproduce_scores():
    rows=pd.read_csv(C.REPORTS_DIR/'direct_backtest.csv')
    scores=pd.read_csv(C.REPORTS_DIR/'direct_scores.csv')
    assert list(scores.h)==list(range(1,27))
    assert (rows.end>rows.Date).all()
    for s in scores.itertuples():
        t=rows[rows.h==s.h]
        assert len(t)==s.n==15*(32-s.h)
        assert np.isclose((t.forecast-t.target).abs().mean(),s.test_mae)
        assert np.isclose((t.Price-t.target).abs().mean(),s.last)
    old=pd.read_csv(C.REPORTS_DIR/'test_predictions.csv')
    joined=rows[rows.h==1].merge(old,left_on=['end','City','Product'],right_on=['Date','City','Product'],validate='1:1')
    assert len(joined)==465 and np.allclose(joined.target,joined.Price_y)
    assert scores.iloc[0].test_mae < (old.Pred-old.Price).abs().mean()

def test_all_paths():
    f=Forecaster()
    for c in C.CITIES:
        for p in C.PRODUCTS:
            out=f.forecast(c,p,26)
            for pt in out['forecast']:
                assert 0<=pt['low']<=pt['price']<=pt['high']
                assert abs(out['last_price']+sum(pt['effects'].values())-pt['price'])<.006
