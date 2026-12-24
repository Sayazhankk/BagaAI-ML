import numpy as np
import pandas as pd
from src.extended import R, D

def test_national_calendar():
    p=pd.read_csv(D/'monthly.csv',parse_dates=['date'])
    assert pd.DatetimeIndex(p.date).equals(pd.date_range('2010-01','2026-11',freq='MS'))
    assert not p[['cpi','food']].isna().any().any()
    a=pd.read_csv(D/'annual.csv')
    assert len(a)==252 and not a.duplicated(['year','product']).any()
    assert a.year.nunique()==17 and a['product'].nunique()==15

def test_regional_coverage():
    df=pd.read_csv(R/'forecast.csv')
    assert len(df)==300 and df.city.nunique()==20 and df['product'].nunique()==15
    assert not df.duplicated(['city','product']).any()
    assert df[['1','4','12','26']].gt(0).all().all()

def test_regional_scores():
    for s in pd.read_csv(R/'scores.csv').itertuples():
        t=pd.read_csv(R/f'test_{s.h}.csv',parse_dates=['week','end'])
        assert len(t)==s.test and t.week.min().year==2026
        assert ((t.end-t.week).dt.days==7*s.h).all()
        assert np.isclose(s.mape,100*((t.prediction-t.actual).abs()/t.actual).mean())
        assert np.isclose(s.naive_mape,100*((t.price-t.actual).abs()/t.actual).mean())
