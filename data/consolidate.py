"""Consolidate the saved release. No scoring or fuzzy inference is performed here."""
from pathlib import Path
import argparse
import re
import pandas as pd
import numpy as np

DATA = Path(__file__).resolve().parent
ROOT = DATA.parent
KEY = ['matchId', 'teamId', 'playerId', 'intervalo']
CORE = 'scores_all.csv.gz'


def decode(text):
    return re.sub(r'\\u([0-9A-Fa-f]{4})', lambda m: chr(int(m[1], 16)), str(text))


def frame(path):
    return pd.read_csv(path, float_precision='round_trip', encoding='utf-8-sig', low_memory=False)


def fixtures(path):
    matches = frame(path)
    match_id = next(k for k in matches if re.fullmatch('w.y?Id', k, re.I))
    teams = []
    for match in matches.to_dict('records'):
        first, second = match['label'].split(',')[0].split(' - ', 1)
        sides = {match[f'team{i}.side']: match[f'team{i}.teamId'] for i in (1, 2)}
        for side, rival in [('home','away'), ('away','home')]:
            teams.append(dict(matchId=match[match_id], teamId=sides[side], team=first if side=='home' else second,
                              opponentId=sides[rival],opponent=second if side=='home' else first,side=side,
                              date_utc=match['dateutc'],venue=match['venue'],duration=match['duration'],
                              gameweek=match['gameweek'],group=match['groupName'],winner=match['winner']))
    table = pd.DataFrame(teams)
    assert len(table)==128 and table.groupby('teamId').team.nunique().max()==1
    return table


def attach(left, other, on, required=True, unique=False):
    collisions = set(left).intersection(other).difference(on)
    if collisions:
        raise ValueError(f'Overlapping fields: {collisions}')
    temp = left.merge(other, on=on, how='left', sort=False, validate='one_to_one' if unique else 'many_to_one',
                      indicator='_merged')
    matched = temp['_merged'].eq('both').sum()
    if required and matched != len(left):
        raise ValueError(f'Incomplete join on {on}: {len(left)-matched} missing')
    if unique and matched != len(other):
        raise ValueError(f'Unmatched right keys: {len(other)-matched} on {on}')
    return temp.drop(columns='_merged')


def assemble(folder, raw, output):
    load = lambda name: frame(folder/name)
    original = load(CORE)
    assert len(original)==23523 and not original.duplicated(KEY).any()
    assert original.matchId.nunique()==64 and original.playerId.nunique()==557
    df = original.copy()
    df['name'] = df.name.map(decode)
    fixtures_csv = next(raw.glob('matches*.csv'))
    df = attach(df, fixtures(fixtures_csv), ['matchId','teamId'])
    players = frame(raw/'players.csv')
    idx = next(k for k in players if re.fullmatch('w.y?Id', k, re.I))
    desc = players[[idx,'foot','height','weight','firstName','lastName']].rename(columns={idx:'playerId'})
    for field in ['firstName','lastName']:
        desc[field] = desc[field].fillna('').map(decode)
    df = attach(df, desc, ['playerId'])
    games = load('games64.csv')
    keep = games.drop(columns=['panel25']).rename(columns=lambda k:'match_'+k if k!='matchId' else k)
    df = attach(df, keep, ['matchId'])
    checks = load('prefix_checks.csv').drop(columns=['source_key'], errors='ignore').rename(columns={'minute':'t'})
    checks = checks.rename(columns={k:'audit_'+k for k in checks if k not in ('matchId','t')})
    df = attach(df,checks,['matchId','t'])
    times = load('clock_pairs.csv.gz').rename(columns={'ordinal':'clock_ordered','nominal':'clock_nominal',
                                                      'delta':'clock_difference'})
    df = attach(df,times,KEY,unique=True)
    comparison = folder/'score_change.csv.gz'
    if comparison.exists():
        comp = frame(comparison).dropna(subset=['score'])[KEY+['v2']].rename(columns={'v2':'reference_v2'})
        df = attach(df,comp,KEY,unique=True)
    change = load('changes.csv')
    team_keys=['matchId','teamId','playerId']
    outgoing=change.rename(columns={'out':'playerId','minute':'exit_minute','in_id':'replacement_id','source':'exit_source'})
    incoming=change.rename(columns={'in_id':'playerId','minute':'sub_entry_minute','out':'replaced_id','source':'sub_entry_source'})
    df=attach(df,outgoing,team_keys,required=False)
    df=attach(df,incoming,team_keys,required=False)
    early=load('pre_exit.csv').dropna(subset=['score'])
    early=early[['matchId','teamId','out','intervalo','minute','in_id','source']].rename(columns={
        'out':'playerId','minute':'target_minute','in_id':'target_in_id','source':'target_source'})
    df=attach(df,early,KEY,required=False,unique=True)
    signals=load('alerts.csv')
    extra=[k for k in signals if k not in original and k not in ['out','minute']]
    df=attach(df,signals[KEY+extra],KEY,required=False,unique=True)
    drops=load('declines.csv').rename(columns={'time':'t'})
    drops=drops.rename(columns={k:'decline_'+k for k in drops if k not in ('matchId','playerId','t')})
    df=attach(df,drops,['matchId','playerId','t'],required=False,unique=True)
    df['window_start']=df.t-5
    df['minutes_in_window']=df.minutes.clip(upper=5)
    df['is_Defender']=df.role.eq('Defender').astype(int)
    df['is_Forward']=df.role.eq('Forward').astype(int)
    df['is_Midfielder']=df.role.eq('Midfielder').astype(int)
    assert df['target'].eq(df.target_minute.notna()).all()
    assert df.entry.eq(df.sub_entry_minute.fillna(0)).all()
    assert df['score'].eq(df['clock_ordered']).all() or np.allclose(df.score,df.clock_ordered,rtol=0,atol=1e-8)
    assert df[['is_Defender','is_Forward','is_Midfielder']].sum(axis=1).eq(1).all()
    assert len(df)==len(original) and not df.duplicated(KEY).any()
    assert df.minutes.lt(5).sum()==281 and df.target.sum()==380
    assert df.score.between(0, 100).all()
    assert (~df.episode | df.score.gt(90)).all()
    assert np.allclose(df.score, np.clip(100 * (1 - df.P) + .25 * df.modifier, 0, 100))
    front=['matchId','date_utc','teamId','team','opponentId','opponent','playerId','name','role',
           'intervalo','window_start','t','minutes','minutes_in_window','window_count',
           'score','rank','rules','P','D','q','base','modifier','fallback']
    post=['winner','match_label','target','target_minute','target_in_id','target_source','exit_minute',
          'replacement_id','exit_source','reference_v2']
    post+= [s for s in df if s.startswith(('match_','decline_','credit_','paired_')) or s in extra]
    post=list(dict.fromkeys(i for i in post if i in df))
    order=front+[i for i in df if i not in front+post]+post
    df=df[order].sort_values(['matchId','t','teamId','rank','playerId'],kind='stable')
    output.parent.mkdir(exist_ok=True,parents=True)
    if output.exists():
        raise FileExistsError(output)
    staging=output.with_suffix('.part')
    if staging.exists():
        raise FileExistsError(staging)
    df.to_csv(staging,encoding='utf-8-sig',index=False,lineterminator='\n')
    check=frame(staging)
    assert check.columns.is_unique and set(original).issubset(check)
    pd.testing.assert_frame_equal(original.drop(columns='name').set_index(KEY).sort_index(),
                                  check[original.columns].drop(columns='name').set_index(KEY).sort_index(),
                                  check_exact=True,check_dtype=False)
    assert check.name.tolist()==df.name.tolist()
    staging.rename(output)
    print(output,len(df),len(df.columns),len(original.columns),output.stat().st_size)
    print('Fields:',[x for x in df if x not in original])
    print('Sample:',df.loc[df.name.eq('Paulinho') & df.t.eq(70) & df.team.eq('Brazil'),
                           ['matchId','team','opponent','t','name','score','rank']].round(2).to_dict('records')[-1:])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=ROOT/'outputs'/'supplement')
    parser.add_argument('--raw',type=Path,default=DATA/'raw')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs'/'world_cup_2018.csv')
    args=parser.parse_args()
    assemble(args.cache,args.raw,args.output)
