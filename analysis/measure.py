"""Analyses on the persisted 64-match replay. All alignment uses complete windows."""
from common import *
from fuzzy_system import motor as mz
import json
out=reports
d=pd.read_csv(out/'replay_scores.csv.gz', low_memory=False)
r=pd.read_csv(out/'changes.csv')
games=pd.read_csv(next(data.glob('matches*csv')))
games=games.rename(columns={id_col(games):'matchId'})
g=games.sort_values([col(games,'dateutc'),'matchId'])
bra=set(g.loc[g.label.str.contains('Brazil'),'matchId'])
assert len(bra)==5
sub25=bra|set(g[~g.matchId.isin(bra)].iloc[:20].matchId)
assert len(sub25)==25
d['panel25']=d.matchId.isin(sub25)
d=d.sort_values(['matchId','teamId','playerId','t']).reset_index(drop=True)
d['current']=100*(1-d.q)
d['base']=100*(1-d.P)
d['sum']=d.groupby(['matchId','playerId']).raw.cumsum()
d['critical']=d.score.gt(90)
d['has_rule']=~d.fallback
d['active_zero']=d.has_rule&d.modifier.abs().lt(1e-8)
d['entry']=d.t-d.minutes
d['position_rank']=d.q*d.n
d['medium']=d.P.between(.35,.65)
d['low_now']=d.q.lt(.35)
d['low_cum']=d.P.lt(.35)
d['slope']=d.groupby(['matchId','playerId']).q.diff()
d['lead_state']=d['rank'].eq(1)
d['short_list']=d['rank'].le(3)
d['window_count']=d.groupby(['matchId','playerId']).cumcount()+1
d['stateful']=d.groupby(['matchId','playerId']).critical.shift(1,fill_value=False)
d['episode']=d.critical&~d.stateful
d['target']=False
X=['matchId','teamId','t']
names=['score','base','current','no_trend','no_time','fixed','minutes_only']
rankkey=[d[x] for x in X]
def rank(s):
    return s.round(8).groupby(rankkey).rank(method='average',ascending=False)
def best(s):
    return s.round(8).eq(s.round(8).groupby(rankkey).transform('max'))
def egroup(mask):
    return mask.groupby(rankkey)
transfer=r.copy()
transfer['t']=((transfer.minute-1)//5)*5
joined=transfer.merge(d.rename(columns={'playerId':'out'}),on=X+['out'],how='left',validate='one_to_one')
print('registered',len(r),joined.score.count(),joined[joined.score.isna()][['matchId','out','minute']].values.tolist())
joined.to_csv(out/'pre_exit.csv',index=False)
ok=joined[joined.score.notna()].copy()
assert ok.t.lt(ok.minute).all()
d['target']=pd.MultiIndex.from_frame(d[X+['playerId']]).isin(pd.MultiIndex.from_frame(ok[X+['out']]))
assert d.target.sum()==len(ok)
print('pre-exit',ok.score.describe().to_list())
print('eligible',d.matchId.nunique(),d.playerId.nunique(),d.groupby(X).ngroups,d.groupby(['matchId','t']).ngroups,d.groupby(['matchId','playerId']).ngroups)
print('results',d.score.mean(),d.score.median(),d.score.std(),d.fallback.sum(),d.active_zero.sum(),d.critical.sum(),d.episode.sum(),d[d.critical].matchId.nunique())
print('prior',d[d.critical].groupby(['matchId','playerId']).ngroups,'late',d[d.fallback].score.max())
print('normalization',d.n.max(),d.base.max(),d.base.gt(90).sum(),d.base.eq(90).sum(),(d.critical&d.base.gt(90)).sum())
def summarize(frame,by):
    stats=frame.groupby(by).agg(players=('playerId','nunique'),rows=('score','size'),mean=('score','mean'),sd=('score','std'),median=('score','median'),p10=('score',lambda x:x.quantile(.1)),p90=('score',lambda x:x.quantile(.9)),above90=('critical','sum'),spells=('episode','sum'),uncovered=('fallback','sum'),pre_exit=('target','sum')).reset_index()
    stats['rate']=stats.above90/stats.rows
    return stats
main=summarize(d,'matchId').merge(games[['matchId','label']],on='matchId')
main['panel25']=main.matchId.isin(sub25)
main.to_csv(out/'games64.csv',index=False)
print('match extrema',main.above90.agg(['min','median','max']).to_list(),main.rows.min(),main.rows.max())
print('panel25',d.panel25.sum(),d[d.panel25].score.mean(),d[d.panel25].critical.sum())
print('Brazil Belgium',main[main.label.str.contains('Brazil - Belgium')].iloc[0].to_dict())
print('position',summarize(d,'role').round(3).to_string(index=False))
summarize(d,'role').to_csv(out/'roles.csv',index=False)
kinds=['score','base','current','no_trend','no_time','fixed','minutes_only']
for a in [0,.1,.25,.5,.75,1.]:
    key='a'+str(a)
    d[key]=(d.base+a*d.modifier).clip(0,100).round(8)
    kinds.append(key)
# Descriptive timing comparators: a team/time query with its full choice set.
metrics=[]
for setting in kinds:
    s=d[setting]
    leader=best(s)
    shift=rank(s)-rank(d.score)
    ranks=rank(s)
    topchanged=egroup(leader!=best(d.score)).any()
    by_match=topchanged.groupby(level=0).sum()
    crossings=egroup(s.gt(90)!=d.score.gt(90)).any()
    maxflags=s.round(8).groupby(rankkey).transform('max')
    fractional=leader/egroup(leader).transform('sum')
    # Fractional credit for each observed exit in the top tied set.
    selected=fractional.where(d.target,0)
    wins=selected.groupby(d.matchId).sum()
    base=100*(1-d.P)
    first=best(d.score)
    paired=~d.fallback
    alerts95=(s>90).astype(int)
    metrics.append([setting,len(s),s.mean(),s.median(),*[(s>h).sum()for h in [70,80,90]],(s>90).groupby(d.matchId).any().sum(),topchanged.sum(),len(topchanged),shift.abs().mean(),(s.gt(90)!=d.critical).sum(),ranks[d.target].mean(),selected.sum(),selected.sum()/d.target.sum(),s[d.target].gt(90).sum()])
    d['rank_'+setting]=ranks
    d['top_'+setting]=leader
    d['credit_'+setting]=selected
    d['paired_'+setting]=np.where(d.target,1/d.groupsize,0)
cols=['setting','n','mean','median','above70','above80','above90','matches90','top_change','groups','rank_shift','cross90','exit_mean_rank','top_hits','top_share','exit90']
table=pd.DataFrame(metrics,columns=cols)
table.to_csv(out/'models.csv',index=False)
print('models',table.iloc[:7,[0,2,6,8,10,12,13,14,15]].round(4).to_string(index=False))
print('chance',d.paired_score.sum()/d.target.sum())
stats=[]
for mid,f in d.groupby('matchId'):
 for model in kinds:
    z=f[model]
    stats.append([mid,mid in sub25,model,len(f),z.mean(),z.gt(90).sum(),f.target.sum(),f['credit_'+model].sum(),f.loc[f.target,'rank_'+model].sum(),(f['top_'+model]!=f.top_score).groupby([f.teamId,f.t]).any().sum()])
bygame=pd.DataFrame(stats,columns=['matchId','panel25','model','n','mean','alerts','exits','hits','rank_sum','changed'])
bygame.to_csv(out/'matches_models.csv',index=False)
print('secondary')
print(bygame[bygame.panel25].groupby('model').agg(dict(n='sum',alerts='sum',hits='sum',exits='sum',changed='sum')).round(2).to_string())
# Paired 95% percentile intervals by whole match, repeated observations stay together.
boot=[]
rng=np.random.default_rng(20270101)
ix=rng.integers(0,64,(5000,64))
matrix=bygame.pivot(index='matchId',columns='model',values='hits').sort_index()
den=bygame.loc[bygame.model.eq('score')].sort_values('matchId').exits.to_numpy()
for name in kinds:
    z=(matrix.score-matrix[name]).to_numpy()
    values=z[ix].sum(axis=1)/den[ix].sum(axis=1)
    boot.append([name,z.sum()/den.sum(),*np.quantile(values,[.025,.975])])
print('intervals',boot[:5])
pd.DataFrame(boot,columns=['model','difference','lo','hi']).to_csv(out/'uncertainty.csv',index=False)
# An internal event-based landmark: crossing from the upper half of the
# previous three ranks to two consecutive lower-quartile windows.
timeline=[]
for (mid,pid),f in d.groupby(['matchId','playerId']):
    f=f.sort_values('t')
    q=f.q.values
    t=f.t.values
    for j in range(4,len(f)):
        if q[j]>.25 or q[j-1]>.25 or np.mean(q[j-4:j-1])<.50 or t[j]-t[j-4]!=20:continue
        row=dict(matchId=mid,playerId=pid,player=f.name.iloc[0],time=t[j],previous=np.mean(q[j-4:j-1]),last=q[j],p=f.P.iloc[j],score=f.score.iloc[j])
        for mod in ['score','base','current','no_trend','no_time']:
            x=f[mod].values
            row[mod+'_delta']=x[j]-x[j-2]
            row[mod+'_90']=bool(x[j]>90)
            row[mod+'_rise']=bool(x[j]-x[j-2]>0.000001)
        timeline.append(row)
        break
decay=pd.DataFrame(timeline)
print('declines',len(decay),decay.matchId.nunique(),decay.filter(regex='delta|rise|_90').median().round(3).to_dict())
print('declines n',decay.filter(regex='rise|_90').sum().to_dict())
decay.to_csv(out/'declines.csv',index=False)
# Alert episodes prior to the recorded move. All references from strictly earlier cutoffs.
prior=d.merge(r[['matchId','minute','out']],left_on=['matchId','playerId'],right_on=['matchId','out'],how='left')
earlier=prior[(prior.t<prior.minute)&prior.critical]
print('any alert before exits',earlier.groupby(['matchId','out']).ngroups)
print('exit flags',ok.query('score>90').shape)
print('high nonexit',d.query('score>90').groupby(['matchId','playerId']).ngroups)
outcomes=prior[prior.episode].copy()
outcomes['gap']=outcomes.minute-outcomes.t
outcomes['followed_10']=outcomes.gap.gt(0)&outcomes.gap.le(10)
outcomes.to_csv(out/'alerts.csv',index=False)
print('within10',outcomes.followed_10.sum())
# Identical cards and otherwise identical inputs: change 0 to 1 for all players.
inputs=mz.sample(d.assign(role=d.role.map(dict(zip(['Defender','Forward','Midfielder'],[mz.role_map()[i] for i in ['DF','FW','MD']])))))
inputs[:,2]=0
no=mz.calculate(inputs)[0]
inputs[:,2]=1
yes=mz.calculate(inputs)[0]
d['card_effect']=yes-no
print('yellow',d.groupby('role').card_effect.agg(['min','max','mean',lambda x:(x>1e-7).sum()]).to_string())
d.to_csv(out/'scores_all.csv.gz',index=False)
# Clock-only changes compared with the same participation and weights.
n=pd.read_csv(out/'nominal_priority.csv.gz').set_index(keys)
o=d.set_index(keys)
n=n.reindex(o.index)
ranks=o.index.intersection(n.index)
assert len(ranks)==len(n)==len(o)
changes=(o.score-n.score).abs()
print('clock',len(changes),changes.gt(1e-8).sum(),changes[changes.gt(1e-8)].index.get_level_values(0).nunique(),changes.mean(),changes.max(),(o.score.gt(90)!=n.score.gt(90)).sum())
crosses=pd.DataFrame({'ordinal':o.score,'nominal':n.score,'delta':o.score-n.score})
crosses.to_csv(out/'clock_pairs.csv.gz')

