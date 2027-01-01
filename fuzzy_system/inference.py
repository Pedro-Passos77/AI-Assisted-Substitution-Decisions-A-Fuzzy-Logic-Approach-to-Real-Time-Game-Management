"""One inference per distinct v2-T input, reused by clock and model contrasts."""
from common import *
from fuzzy_system import motor as mz
import hashlib
from scipy.stats import rankdata
from itertools import chain
def apply():
    mz.configure()
    paths=['ordered','nominal']
    frames=[]
    for tag in paths:
        f=pd.read_csv(reports/(tag+'.csv.gz'),float_precision='round_trip')
        f=f.loc[f.role!=mz.role_map()['GK']].copy()
        f['clock']=tag
        assert (f.minutes>0).all() and f.matchId.nunique()==64
        frames.append(f)
    z=pd.concat(frames,ignore_index=True)
    vec=mz.sample(z)
    unique,back=np.unique(vec,axis=0,return_inverse=True)
    full,mod,H=mz.calculate(unique)
    print('firing near zero',sum((H.max(axis=1)>0)&(H.max(axis=1)<=1e-9)))
    z['score']=full[back]
    z['modifier']=mod[back]
    z['fallback']=H[back].max(axis=1)<=0
    z['base']=100*(1-z.P)
    z['slice']=100*(1-z.q)
    print('Clock pass',len(unique),len(z))
    for key,f in z.groupby('clock'):
        f.to_csv(reports/(key+'_priority.csv.gz'),index=False)
    d=z[z.clock.eq('ordered')].copy()
    matrix=vec[d.index]

    cache=reports/'ablated.npz'
    token=hashlib.sha256(source_key().encode() + matrix.tobytes()).hexdigest()
    cached = None
    if cache.exists():
        with np.load(cache) as vals:
            if vals['token'].item() == token:
                cached = {key: vals[key] for key in ('no_trend','no_time','fixed')}
    if cached is not None:
        for key in ('no_trend','no_time','fixed'):d[key]=cached[key]
    else:
        d['no_trend']=mz.calculate(matrix,('Momentum',))[0]
        d['no_time']=mz.calculate(matrix,('Momentum','Min_'))[0]
        d['fixed']=mz.calculate(matrix*np.array([1,0,1,1,1,1,1,1,1,1]))[0]
        np.savez_compressed(cache,token=token,**{key:d[key] for key in ('no_trend','no_time','fixed')})
    d['minutes_only']=d.minutes
    d['groupsize']=d.groupby(group).playerId.transform('size')
    d['rank']=d.score.round(8).groupby([d[k] for k in group]).rank(ascending=False,method='average')
    d['top']=d.score.round(8).eq(d.score.round(8).groupby([d[k] for k in group]).transform('max'))
    d['rules']=[' '.join(r for r,v in zip(mz.order,row) if v>0) for row in H[back][d.index]]
    for i,label in enumerate(mz.order):
        d[label]=H[back][d.index,i]
    assert np.isfinite(d.score).all() and (d.rules.eq('')==d.fallback).all()
    role=mz.role_map()
    d.role=d.role.map({role[k]:v for k,v in zip(['DF','MD','FW'],['Defender','Midfielder','Forward'])})
    assert d.role.notna().all()
    d.to_csv(reports/'replay_scores.csv.gz',index=False)
    if next(archive.glob("*.csv.gz"), None) is None:
        return
    previous=v2()
    history=previous.set_index(keys)
    pairs=d.set_index(keys)
    comp=history.Final_Priority.to_frame('v2').join(pairs[['score','P','D','q','t']],how='outer')
    comp.to_csv(reports/'score_change.csv.gz')
    print('freeze',len(previous),'paired',len(comp.dropna()),'new',comp.v2.isna().sum(),'retired',comp.score.isna().sum())
    for tag,f in z.groupby('clock'):
        print(tag,len(f),f.score.mean(),f.score.median(),f.fallback.sum(),f.score.gt(90).sum())
    print('v2 comparison',comp.eval('abs(v2-score)').describe())
    print('team size',d.groupsize.agg(['min','max']))
    print(d.groupby('role').score.agg(['mean','count']))
    print('fuzzy gaps',d.fallback.value_counts())
    print('no goals yield',d.goals.max(),d.assists.max())
    print('examples',d.loc[d.matchId.eq(2058011)&d.name.str.contains('Paulinho|Lukaku|Jesus')&d.t.isin([35,55,70,85]),['t','name','score','P','D','q']].round(5).to_string(index=False))
if __name__=='__main__':apply()
