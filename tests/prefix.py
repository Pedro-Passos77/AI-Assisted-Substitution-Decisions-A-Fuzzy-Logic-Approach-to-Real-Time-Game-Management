"""Prefix test using provider events sliced BEFORE graph construction and scoring."""
from common import *
from metric_calculator.replay import setup,kernel,release
from fuzzy_system import motor as mz
import ast
import hashlib
from multiprocessing import Pool
def init():
    global raw,initial,subs,known,reference
    raw,dates,initial,subs=setup()
    raw={mid:x.copy() for mid,x in raw.groupby('matchId')}
    known={}
    prev=pd.read_csv(reports/'ordered.csv.gz',float_precision='round_trip')
    # Only immutable player attributes are read from the pre-game file.
    players=roster_data()[1].set_index(id_col(roster_data()[1]))
    for m,date in dates.items():
        known[m]={}
        for pid in set(prev.loc[prev.matchId==m,'playerId']):
            pl=players.loc[pid]
            birth=pd.Timestamp(pl.birthDate)
            age=25 if pd.isna(birth) else date.year-birth.year-((date.month,date.day)<(birth.month,birth.day))
            known[m][pid]=(mz.role_map()[ast.literal_eval(pl.role)['code2']],age)
    reference=pd.read_csv(reports/'replay_scores.csv.gz',float_precision='round_trip')
def check(mid):
    raw_match=raw[mid]
    ref=reference[reference.matchId==mid]
    subs_m=subs[subs.matchId==mid]
    state={}
    out=[]
    # The announced extra-time period authorizes the next checkpoint.
    for t in range(5,121 if {'E1','E2'}.intersection(raw_match.matchPeriod) else 91,5):
        phase=0 if t<=45 else 1 if t<=90 else 2 if t<=105 else 3
        age=t-[0,45,90,105][phase]
        period=raw_match.matchPeriod.map({'1H':0,'2H':1,'E1':2,'E2':3})
        keep=period.lt(phase)|(period.eq(phase)&raw_match.eventSec.lt(age*60))
        prefix=raw_match.loc[keep].copy()
        # A prefix keeps the actions and lineup changes available by its endpoint.
        visible=release(prefix,True)
        block=visible[visible.k.eq(t//5-1)]
        assert block.id.isin(prefix.id).all()
        feats=kernel(block,'prefix').set_index(['teamId','playerId'])
        active={tid:dict(players) for (match,tid),players in initial.items() if match==mid}
        for sub in subs_m[subs_m.minute.le(t)].sort_values('minute').itertuples():
            active[sub.teamId].pop(sub.out,None)
            if sub.minute<t:active[sub.teamId][sub.in_id]=sub.minute
        for pid in visible[visible.dismiss].playerId:
            for team in active.values():team.pop(pid,None)
        rows=[]
        for tid,members in active.items():
            for pid,start in members.items():
                pos,years=known[mid][pid]
                if pos==mz.role_map()['GK']:continue
                x=feats.loc[(tid,pid)] if (tid,pid) in feats.index else {}
                rows.append(dict(playerId=pid,teamId=tid,role=pos,minutes=t-start,age=years,raw=x.get('raw',0),g=x.get('g',0),a=x.get('a',0),y=x.get('card',0)))
        snap=pd.DataFrame(rows).set_index('playerId').sort_index()
        target=ref[ref.t.eq(t)].set_index('playerId').sort_index()
        assert snap.index.equals(target.index),(mid,t,'eligibility',set(snap.index)^set(target.index))
        for role,ids in snap.groupby('role').groups.items():
            snap.loc[ids,'q']=snap.loc[ids,'raw'].rank(pct=True) if len(ids)>1 else .5
        for pid,row in snap.iterrows():
            total,n,prev,g,a,y=state.get(pid,(0,0,0,0,0,0))
            # Match pandas compensated cumulative addition, including ties.
            if '_lost' not in state:
                state['_lost']={}
            lost=state['_lost'].get(pid,0.)
            dep=row.q-lost
            running=total+dep
            state['_lost'][pid]=(running-total)-dep
            total=running
            P=total/(n+1)
            state[pid]=(total,n+1,P,g+row.g,a+row.a,max(y,int(row.y)))
            snap.loc[pid,['P','D','goals','assists','yellow']]=[P,P-prev if n else 0,g+row.g,a+row.a,max(y,int(row.y))]
        values,modifier,fired=mz.calculate(mz.sample(snap))
        snap['score']=values
        snap['modifier']=modifier
        for j,name in enumerate(mz.order):snap[name]=fired[:,j]
        cols=['raw','q','P','D','yellow','minutes','age','goals','assists','score','modifier']+mz.order
        err=(snap[cols]-target[cols]).abs()
        peak=err.max().max()
        assert np.isfinite(err).all().all() and peak<1e-7,(mid,t,err.max().nlargest(4),err.idxmax().head(3))
        out.append([mid,t,len(prefix),len(block),len(snap),len(cols),peak])
    return out
if __name__=='__main__':
    from metric_calculator import replay
    from fuzzy_system import motor
    archive=reports/'prefix_checks.csv'
    matches=sorted(pd.read_csv(reports/'changes.csv').matchId.unique())
    assert len(matches)==64
    from hashlib import sha256
    fingerprint = sha256(source_key().encode())
    for input_file in (reports/'ordered.csv.gz', reports/'replay_scores.csv.gz', reports/'changes.csv'):
        with input_file.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                fingerprint.update(chunk)
    token = fingerprint.hexdigest()
    if archive.exists():
        done=pd.read_csv(archive)
        if 'source_key' in done and done.source_key.eq(token).all():
            matches=[m for m in matches if m not in set(done.matchId)]
        else:
            archive.replace(archive.with_name('prefix_checks.previous.csv'))
    with Pool(4,initializer=init) as pool:
        for part in pool.imap_unordered(check,matches):
            check_df=pd.DataFrame(part,columns=['matchId','minute','prefix_size','block_events','players','variables','max_abs_diff'])
            check_df["source_key"] = token
            check_df.to_csv(archive,mode='a',index=False,header=not archive.exists())
            print(check_df.matchId.iloc[0],len(part),check_df.max_abs_diff.max())
    final=pd.read_csv(archive)
    assert final.players.sum()==23523 and final.matchId.nunique()==64
    print(final.shape,len(final),final.players.sum(),final.max_abs_diff.max())
