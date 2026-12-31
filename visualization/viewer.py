from common import *
import json,re

HERE.mkdir(parents=True, exist_ok=True)
if __name__ == '__main__' and len(sys.argv)>1:
    x=pd.read_csv(sys.argv[1],low_memory=False,float_precision='round_trip').copy()
    g=x[['matchId','match_label']].drop_duplicates().rename(columns={'match_label':'label'})
else:
    x=pd.read_csv(reports/'scores_all.csv.gz',low_memory=False)
    g=pd.read_csv(reports/'games64.csv')
R=[k for k in x if re.fullmatch('R[0-9][0-9][ab]?',k)]
x['name']=x.name.str.replace(r'\\u([a-f0-9A-F]{4})',lambda x:chr(int(x[1],16)),regex=True)
x['path']=x.name
x['why']=['  '.join('%s %.3f'%(k,v)for k,v in zip(R,a) if v>0) for a in x[R].to_numpy()]
x['forces']=x.why.where(~x.fallback,'Fallback')
matches={}
for key,df in x.groupby('matchId'):
    label=g[g.matchId.eq(key)].label.iloc[0].split(',')[0]
    teams={}
    for tt in df.teamId.unique():
        groups=df[df.teamId.eq(tt)].sort_values(['t','rank'])
        teams[str(tt)]=json.loads(groups[['playerId','path','t','rank','score','q','P','D','modifier','forces','minutes','n','raw','yellow','goals','assists','age','role','base']].to_json(orient='values',double_precision=7))
    matches[str(key)]=[label,teams]
template="""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Match audit | World Cup 2018</title>
<style>body{font:16px system-ui;margin:auto;padding:4vw;color:#153146;max-width:1250px;background:#f5f6f2}h1{font:600 34px Georgia}label{display:flex;gap:6px;flex-direction:column;font-size:14px;font-weight:600}header{display:flex;gap:20px;flex-wrap:wrap}select,input{padding:10px;border:1px solid #78898f;background:white;border-radius:4px;color:inherit;font:inherit}main{margin-top:26px;display:grid;grid-template-columns:1fr 1fr;gap:20px}section{background:white;padding:18px;overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px 6px;border-bottom:1px solid #ddd;text-align:right}th:nth-child(2),td:nth-child(2){text-align:left}button{background:none;border:0;color:#00665e;font:inherit;text-decoration:underline;cursor:pointer}tr.active{background:#e3f2ee}h2{font-size:21px}strong{color:#00665e}p{line-height:1.52}small{color:#455863}.note{color:#9f401a}svg{width:100%}summary{cursor:pointer} @media(max-width:960px){main{grid-template-columns:1fr}} </style>
<h1>Match audit &nbsp; / &nbsp; World Cup 2018</h1>
<header><label>Fixture<select id="game"></select></label><label>Team ID<select id="team"></select></label><label>Checkpoint<select id="minute"></select></label><label>Context weight<select id="alpha"><option>0</option><option>0.10</option><option selected>0.25</option><option>0.50</option><option>0.75</option><option>1.00</option></select></label></header>
<main><section><h2>Review order</h2><p>Choose a player to inspect the evidence at this checkpoint.</p><table><thead><tr><th>Rank</th><th>Player</th><th>Min</th><th>Latest q</th><th>Score</th></tr></thead><tbody id="rows"></tbody></table></section><section id="detail" aria-live="polite"></section></main>
<p>Priority ranges from 0 to 100. Higher values place the player earlier in the review queue. Data are restricted to eligible outfield windows. Rank ties use the average rank. Display precision may hide small differences.</p>
<details><summary>How to read the record</summary><p>Role comparisons pool both sides. The latest fraction is the player's average ascending rank divided by the number of peers. The mean uses all eligible fractions since entry. The card flag is cumulative. Firing strength ranges from 0 to 1. The inverse mean plus the weighted centroid yields the displayed score, clipped at 0 and 100. The nominal clock releases new data at five-minute boundaries. See the executable rule table in the article for the exact premises.</p></details>
<script>
const data=DATASET;
const get=id=>document.getElementById(id),game=get('game'),team=get('team'),minute=get('minute'),gain=get('alpha');
let who=null;function options(sel,pairs,preferred){sel.replaceChildren(...pairs.map(([v,t])=>new Option(t,v)));if(pairs.some(x=>x[0]==preferred))sel.value=preferred}
function fixture(){options(team,Object.keys(data[game.value][1]).map(v=>[v,v]),6380);clock()}
function clock(){options(minute,[...new Set(data[game.value][1][team.value].map(a=>a[2]))].map(v=>[v,v+' min']),70);show()}
function val(a){return Math.min(100,Math.max(0,100*(1-a[6])+Number(gain.value)*a[8]))}
function fmt(x){return x.toFixed(2)}
function esc(x){return String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')}
function show(){
let t=Number(minute.value),hist=data[game.value][1][team.value].filter(a=>a[2]<=t),u=hist.filter(a=>a[2]==t).sort((a,b)=>val(b)-val(a));
let p=u.find(a=>a[0]==who)||u[0];who=p[0];
const rank=a=>1+u.filter(b=>val(b)-val(a)>1e-8).length+(u.filter(b=>Math.abs(val(b)-val(a))<=1e-8).length-1)/2;
get('rows').innerHTML=u.map(a=>'<tr class="'+(a[0]==who?'active':'')+'"><td>'+rank(a)+'</td><td><button onclick="who='+a[0]+';show()">'+esc(a[1])+'</button></td><td>'+a[10]+'</td><td>'+a[5].toFixed(3)+'</td><td><b>'+fmt(val(a))+'</b></td></tr>').join('');
let q=hist.filter(a=>a[0]==who),X=a=>32+423*a[2]/t,Y=n=>145-1.3*n;
let chart='<svg viewBox="0 0 485 184" role="img" aria-label="Priority timeline through selected minute">'+[0,50,90].map(n=>'<path d="M32 '+Y(n)+'h426" stroke="#c3cccc"/><text x="2" y="'+(Y(n)+4)+'" font-size="12">'+n+'</text>').join('');
for(let [f,c] of [[a=>a[18],'#79889a'],[val,'#00665e']])chart+='<polyline points="'+q.map(a=>X(a)+','+Y(f(a))).join(' ')+'" fill="none" stroke="'+c+'" stroke-width="2.6"/>';
chart+=q.map(a=>'<circle fill="#00665e" cx="'+X(a)+'" cy="'+Y(val(a))+'" r="3.5"><title>'+a[2]+' min / '+fmt(val(a))+'</title></circle>'+(a[2]%15==0||t<=10?'<text y="168" text-anchor="middle" font-size="12" x="'+X(a)+'">'+a[2]+'</text>':'')).join('')+'</svg>';
get('detail').innerHTML='<h2>'+esc(p[1])+' · '+t+'′</h2><small>'+p[17]+' · Age '+p[16]+' · '+p[10]+' minutes played</small><p><strong>Priority '+fmt(val(p))+'</strong> &nbsp; / &nbsp; Rank '+rank(p)+(val(p)>90?' · Over 90':'')+'</p>'+chart+'<small>Green · priority &nbsp; Grey · inverse mean</small><p>Raw contribution '+p[12].toFixed(3)+'<br>Latest rank fraction '+p[5].toFixed(4)+' in a group of '+p[11]+'<br>Running mean '+p[6].toFixed(6)+'<br>Change '+p[7].toFixed(6)+'<br>Goals '+p[14]+' · Assists '+p[15]+' · Yellow '+p[13]+'</p><p>Base '+fmt(p[18])+' + '+gain.value+' × ('+fmt(p[8])+') → <strong>'+fmt(val(p))+'</strong></p><b>Firing strengths</b><p class="note">'+esc(p[9])+'</p>';
}
options(game,Object.entries(data).map(([k,v])=>[k,v[0]]),2058011);
game.onchange=fixture;team.onchange=clock;minute.onchange=show;gain.onchange=show;fixture();who=data[game.value][1][team.value].find(a=>a[1]=='Paulinho')[0];show();
</script></html>"""
(HERE/'Replay.html').write_text(template.replace('DATASET',json.dumps(matches,separators=(',',':'),ensure_ascii=False).replace('</','<\\/')),encoding='utf8')
print(len(matches),sum(len(u) for a,b in matches.values() for u in b.values()))

