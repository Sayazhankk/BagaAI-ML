"""Direct multi-horizon challenger. Never use a test residual for fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor,Pool
from . import config as C
from .features import build_features
from .evaluate import chronological_split

BASE=['price','d1','d3','d8','d12','regional','year_sin','year_cos','city','product']
EXTRA=['cpi','food','usd','brent']
def design(df):
    df=df.sort_values(['City','Product','Date']).copy()
    g=df.groupby(['City','Product']).Price
    df['price']=df.Price
    for n in (1,3,8,12):
        df['d'+str(n)]=df.Price-g.shift(n)
    df['regional']=df.groupby(['Date','Product']).d1.transform('median')
    phase=df.Date.dt.dayofyear*2*np.pi/365.25
    df['year_sin']=np.sin(phase)
    df['year_cos']=np.cos(phase)
    df['city']=df.City
    df['product']=df.Product
    eco=pd.read_csv(C.DATA_DIR/'official/economy.csv').set_index('month')
    oil=pd.read_csv(C.PROC_DIR/'external/brent_usd_bbl.csv')
    eco['brent']=oil.groupby(oil.date.str[:7]).value.mean()
    df['month']=(df.Date.dt.to_period('M')-2).astype(str)
    return df.join(eco,on='month').dropna(subset=BASE+EXTRA).reset_index(drop=True)

def run():
    df=pd.read_csv(C.CLEAN_CSV,parse_dates=['Date'])
    tr,va,te,_=chronological_split(build_features(df))
    a,b=tr.Date.max(),va.Date.max()
    frame=design(df)
    if len(frame) != len(df)-12*15:
        raise ValueError("Missing price or lagged macro observations. Refresh the source series.")
    def build(h):
        f=frame.copy()
        g=f.groupby(['City','Product'])
        f['target']=g.Price.shift(-h)
        f['end']=g.Date.shift(-h)
        return f
    def model(train,features):
        return CatBoostRegressor(iterations=68,depth=4,learning_rate=.085,loss_function='MAE',
          cat_features=['city','product'],random_seed=42,thread_count=2,verbose=False,
          allow_writing_files=False).fit(train[features],train.target-train.Price)
    forecasts={};scores=[];test_rows=[];drivers={}
    for h in range(1,27):
        f=build(h)
        v=f[(f.Date>=a)&(f.end<=b)]
        t=f[(f.Date>=b)&f.end.notna()]
        live=f[f.Date==df.Date.max()]
        assert len(live)==15 and len(v) and len(t)
        def candidates(cut,part):
            subset=f[f.end<=cut]
            return {'last':np.zeros(len(part)),'trend':part.d1.to_numpy()*.45*min(h,3),
                    'local':model(subset,BASE).predict(part[BASE]),
                    'macro':model(subset,BASE+EXTRA).predict(part[BASE+EXTRA])}
        vp=candidates(a,v)
        err=lambda rows,delta:np.abs((rows.target-rows.Price).values-delta)
        # Modest shrinkage grid chosen on validation only.
        loss,name,w=min((float(err(v,p*weight).mean()),k,weight) for k,p in vp.items()
                        for weight in ([1.] if k=='last' else [.25,.5,.75,1.]))
        validation_error=err(v,w*vp[name])
        radii=pd.Series(validation_error,index=v.index).groupby(v.Product).quantile(.8)
        tp=candidates(b,t)
        delta=tp[name]*w
        test=t[['City','Product','Date','end','target','Price']].copy()
        test['h']=h
        test['forecast']=test.Price+delta
        test_rows.append(test)
        score=dict(h=h,method=name,weight=w,val_mae=loss,test_mae=err(t,delta).mean(),
           rmse=np.sqrt(np.mean(err(t,delta)**2)),mape=100*np.mean(err(t,delta)/t.target.values),
           n=len(t),coverage=float(np.mean(err(t,delta)<=t.Product.map(radii).values)),
           **{k:err(t,p).mean() for k,p in tp.items()})
        scores.append(score)
        cols=BASE if name=='local' else BASE+EXTRA
        if name in ('local','macro'):
            m=model(f[f.target.notna()],cols)
            m.save_model(str(C.MODELS_DIR/f'direct_{h}.cbm'))
            sv=m.get_feature_importance(Pool(live[cols],cat_features=['city','product']),type='ShapValues',thread_count=2)
            effects=[dict(zip(cols+['base'],r*w)) for r in sv]
        elif name=='trend':effects=[{'d1':i*.45*min(h,3)*w} for i in live.d1]
        else:effects=[{'persistence':0.} for _ in range(len(live))]
        for r,values in zip(live.itertuples(),effects):
            key=r.City+'_'+r.Product
            pred=max(.01,r.Price+sum(values.values()))
            margin=radii[r.Product]
            forecasts.setdefault(key,[]).append(dict(horizon=h,date=(r.Date+pd.Timedelta(weeks=h)).date().isoformat(),
                price=round(pred,2),low=round(max(0,pred-margin),2),high=round(pred+margin,2),effects=values))
        print(h,name,w,round(score['test_mae'],3),round(score['last'],3),flush=True)
    pd.concat(test_rows).to_csv(C.REPORTS_DIR/'direct_backtest.csv',index=False)
    pd.DataFrame(scores).to_csv(C.REPORTS_DIR/'direct_scores.csv',index=False)
    temp=C.MODELS_DIR/'direct.tmp'
    temp.write_text(json.dumps(dict(scores=scores,paths=forecasts),allow_nan=False))
    temp.replace(C.MODELS_DIR/'direct.json')
    from .diagnostics import run as diagnostics
    diagnostics()
if __name__=='__main__':run()
