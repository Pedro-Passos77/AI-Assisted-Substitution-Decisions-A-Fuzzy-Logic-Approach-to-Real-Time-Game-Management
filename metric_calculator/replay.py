"""Five-minute replay. Reads raw events and roster changes in release order.
v2 is imported read-only. Every directory is resolved relative to this file.
"""
from common import *
from fuzzy_system import motor as mz
from itertools import groupby
import json,math
from metric_calculator import pass_graph as src
weights=ast.literal_eval(next(x.value for x in ast.walk(ast.parse(inspect.getsource(function(src,'heuristic'))))
           if isinstance(x,ast.Assign) and isinstance(x.value,ast.Dict) and len(x.value.keys)>=10))
# Freeze normalized aliases for this experiment. Unmapped names receive zero.
norm=next(v for k,v in vars(src).items() if k.startswith('normaliz') and 'name' in k)
events_allowed=['Pass-Simple pass','Pass-Smart pass','Shot-Shot','Foul-Foul']
frozen_weights={k:w for k,w in weights.items() if k in {norm(k) for k in events_allowed} or k.startswith('pg_')}
assert len(frozen_weights)==8,frozen_weights
offset={'1H':0,'2H':45,'E1':90,'E2':105}
boundary={'1H':45,'2H':90,'E1':105,'E2':120}
m,p=roster_data()
p=p.set_index(id_col(p))
pos=mz.role_map()
def seed(mid):
    return int(mid)%1000000
def setup():
    inputs=read_events()
    matches={}
    replacements=[]
    initial={}
    for rec in m.to_dict('records'):
        mid=rec[id_col(m)]
        date=pd.Timestamp(rec[col(m,'dateutc')])
        names=set()
        for team in ast.literal_eval(rec['teamsData']).values():
            tid=team['teamId']
            fmt=team['formation']
            initial[mid,tid]={x['playerId']:0. for x in fmt['lineup']}
            changes=fmt['substitutions']
            for event in changes if isinstance(changes,list) else []:
                replacements.append([mid,tid,event['playerOut'],event['playerIn'],int(event['minute']),'match sheet'])
            if (mid,tid)==(2057988,14855):
                ids=p.loc[[107623,349687]]
                if len(ids)==2 and ids.index[0] in [x['playerId'] for x in fmt['bench']]:
                    coming=107623
                    going=349687
                    if going in [x['playerIn'] for x in changes] and coming not in [x['playerIn'] for x in changes]:
                        replacements.append([mid,tid,going,coming,79,'FIFA technical report, Korea Republic - Germany'])
        matches[mid]=date
    subs=pd.DataFrame(replacements,columns=['matchId','teamId','out','in_id','minute','source'])
    assert len(subs)==382,len(subs)
    subs.to_csv(reports/'changes.csv',index=False)
    return inputs,matches,initial,subs

def release(e,judge):
    # t=45 excludes first-half added time. A subsequent score may carry that
    # time forward, with true period order retained inside the next window.
    sec=e.eventSec.to_numpy()
    o=e.matchPeriod.map(offset).to_numpy()
    end=e.matchPeriod.map(boundary).to_numpy()
    assert np.isfinite(o).all() and (sec>=0).all()
    t=o+sec/60
    block=np.minimum(t,end) if judge else t
    e=e.copy()
    e['k']=(np.floor(block/5)).astype(int)
    # Equal timestamps are not identities. Preserve distinct actions in feed order.
    if 'id' in e:
        duplicate = e.id.notna() & e.duplicated(['matchId', 'id'])
        e = e.loc[~duplicate].copy()
        keep = ~duplicate.to_numpy()
        o, sec, t = o[keep], sec[keep], t[keep]
    e['order']=o*6000+sec if judge else t*60
    e['goal']=e.subEventName.isin(['Shot','Free kick shot','Penalty'])&e.tags.str.contains(r'\b101\b')&~e.tags.str.contains(r'\b102\b')
    e['helper']=e.tags.str.contains(r'\b301\b')
    e['dismiss']=e.tags.str.contains(r'\b(?:1701|1703)\b')
    e['book']=e.tags.str.contains(r'\b1702\b')
    return e

def kernel(e,unit):
    # No event, even with an eligible player id, enters a different time block.
    # The locked code calculates graph features separately by game, side and block.
    part=e.copy()
    part['eventSec']=part['order']
    part['matchPeriod']='1H'
    with open(os.devnull,'w') as muted,redirect_stdout(muted),redirect_stderr(muted):
        events=function(src,'preprocess')(part,300)
        events['intervalo']=events.k
        ft=col(events,'^feature_norm$')
        players=events[events.playerId.gt(0)]
        frame=players[keys].drop_duplicates().set_index(keys)
        counts=players.groupby(keys+[ft]).size().unstack(fill_value=0)
        frame=frame.join(counts)
        frame=function(src,'pass_graph')(events,frame).fillna(0)
        W=[c for c in frozen_weights if c in frame]
        linear=sum((frame[c].astype(float)*frozen_weights[c] for c in W),start=0.)
        shares=frame['pg_pagerank']
        stats=part.groupby(['matchId','teamId','playerId','k']).agg(g=('goal','sum'),a=('helper','sum'),card=('book','max'))
        stats.index.names=keys
        result = stats.join(pd.DataFrame({'linear': linear, 'pagerank': shares}, index=frame.index),
                            how='outer').fillna(0)
        technical = .8 * result.linear + .2 * result.g
        result['net'] = src.scaled_network(technical, result.pagerank)
        result['raw'] = (.75 * technical + .25 * result.net).round(11)
        return result.reset_index()

def stream(e,initial,changes,dates,mode,observer=False):
    # Read the current period plus its earlier periods, never the result or winner.
    results=[]
    players={}
    for mid,actions in e.groupby('matchId',sort=True):
        starters={key[1]:dict(ids) for key,ids in initial.items() if key[0]==mid}
        swaps=changes[changes.matchId==mid].sort_values('minute').to_dict('records')
        for k in range(24):
            t=(k+1)*5
            if t>90 and not actions.matchPeriod.isin(['E1','E2']).any():break
            if mode=='nominal' and t>actions.order.max()/60:break
            retained=actions[actions.k<=k] if observer else actions
            if t>90 and not retained.matchPeriod.isin(['E1','E2']).any():continue
            current=retained[retained.k.eq(k)]
            dismiss=set(current.loc[current.dismiss,'playerId'])
            for change in swaps:
                tm=change['minute']
                team=starters[change['teamId']]
                if t-5<=tm<t:
                    team.pop(change['out'],None)
                    team[change['in_id']]=tm
            for tid,team in starters.items():
                for player in dismiss:team.pop(player,None)
                assert len(team)<=11
                at_boundary={x['out'] for x in swaps if x['teamId']==tid and x['minute']==t}
                for pid,start in team.items():
                    if pid in at_boundary:continue
                    if (mid,pid) not in players:
                        row=p.loc[pid]
                        birth=pd.Timestamp(row.birthDate)
                        when=dates[mid]
                        years=when.year-birth.year-((when.month,when.day)<(birth.month,birth.day)) if not pd.isna(birth) else 25
                        players[mid,pid]=(pos[ast.literal_eval(row.role)['code2']],years,row.shortName)
                    role,age,name=players[mid,pid]
                    results.append([mid,tid,pid,k,t,t-start,age,role,name])
    ans=pd.DataFrame(results,columns=keys+['t','minutes','age','role','name'])
    return ans

def finalize(rows,events):
    d=rows.merge(events,on=keys,how='left',validate='one_to_one')
    d[['linear','pagerank','net','raw','g','a','card']]=d[['linear','pagerank','net','raw','g','a','card']].fillna(0)
    d=d.sort_values(['matchId','playerId','intervalo']).reset_index(drop=True)
    d['card']=d.card.astype(int)
    pp=d.groupby(['matchId','playerId'])
    d['yellow']=pp['card'].cummax().astype(int)
    d['goals']=pp.g.cumsum()
    d['assists']=pp.a.cumsum()
    g=d.groupby(['matchId','intervalo','role']).raw
    d['n']=g.transform('size')
    d['q']=g.rank(pct=True).where(d.n.gt(1),.5)
    d['P']=pp.q.cumsum()/(pp.cumcount()+1)
    d['D']=pp.P.diff().fillna(0)
    return d

def main():
    raw,dates,starters,subs=setup()
    print('frozen mapping',frozen_weights)
    (reports/'weights.json').write_text(json.dumps(frozen_weights,indent=2))
    from hashlib import sha256
    # Fingerprint the already loaded feed, including row order, without a second file read.
    feed = pd.util.hash_pandas_object(raw, index=False).to_numpy()
    key = sha256(source_key().encode() + feed.tobytes()).hexdigest()[:20]
    parts=[]
    for name in ['ordered','nominal']:
        e=release(raw,name=='ordered')
        cache=reports/(name+'_'+key+'_features.csv.gz')
        if cache.exists():
            feats=pd.read_csv(cache,float_precision='round_trip')
        elif name=='nominal':
            earlier=parts[0]
            eligible=e.loc[e.k.lt(24)].groupby(['matchId','k'])
            diff=eligible['id'].apply(lambda values:tuple(values))
            prev=release(raw,True).groupby(['matchId','k'])['id'].apply(tuple)
            changes=diff[diff!=prev.reindex(diff.index)].index
            modified=e[pd.MultiIndex.from_frame(e[['matchId','k']]).isin(changes)]
            stable=earlier[~pd.MultiIndex.from_frame(earlier[['matchId','intervalo']]).isin(changes)]
            feats=pd.concat([stable,kernel(modified,name)],ignore_index=True)
        else:
            feats=kernel(e,name)
        if not cache.exists():feats.to_csv(cache,index=False)
        parts.append(feats)
        roster=stream(e,starters,subs,dates,name)
        state=finalize(roster,feats)
        state.to_csv(reports/(name+'.csv.gz'),index=False,float_format='%.17g')
        print(name,len(state),state.matchId.nunique(),state.groupby(['matchId','intervalo']).ngroups)
        if name=='ordered':
            print('goals active',state.g.sum(),state.a.sum(),'actions',len(e))
            print('counts',state.groupby('role').size())
            print('Brazil',state[(state.matchId==2058011)&state.name.eq('Paulinho')].tail(1)[['q','P','D','t']])
if __name__=='__main__': main()
