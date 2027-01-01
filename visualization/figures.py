from common import *
from hashlib import sha256
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
dst=HERE/'figures'
dst.mkdir(exist_ok=True)
d=pd.read_csv(reports/'scores_all.csv.gz')
m=pd.read_csv(reports/'games64.csv')
d['name'] = d.name.str.replace(r'\\u([0-9a-fA-F]{4})', lambda m: chr(int(m[1], 16)), regex=True)
z=d[d.matchId.eq(2058011)]
navy='#16314a';accent='#a43d1b';teal='#006964'
plt.rcParams.update({'font.size':9,'text.color':navy,'axes.labelcolor':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.edgecolor':'#bcc4cd','xtick.color':navy,'ytick.color':navy,'pdf.fonttype':42,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
def save(f,file):
    f.savefig(dst/(file+'.pdf'),bbox_inches='tight',pad_inches=.05)
    plt.close(f)
for side,team in [('Brazil',6380),('Belgium',5629)]:
    u=z[z.teamId.eq(team)]
    paths=sorted([x for k,x in u.groupby('playerId')],key=lambda x:(x.t.min(),-x.score.iloc[-1]))
    f,ax=plt.subplots((len(paths)+2)//3,3,figsize=(7.3,4.6),sharex=True,sharey=True,layout='constrained')
    for a in ax.flat:a.axis('off')
    for a,x in zip(ax.flat,paths):
        a.axis('on')
        a.set(ylim=(-3,104),xlim=(0,90),xticks=[5,45,90],yticks=[0,50,90])
        a.grid(axis='y',color='#dedede',lw=.55)
        a.axhline(90,ls=':',color=accent)
        a.plot(x.t,x.base,color='#566371',ls='--',lw=1)
        a.plot(x.t,x.score,color=teal,lw=1.6)
        r=x.iloc[-1]
        a.scatter(r.t,r.score,c=accent,s=14,zorder=4,clip_on=False)
        a.set_title(r['name'],loc='left',fontsize=8.7,fontweight='bold')
        a.set_title('%d\'  %.1f'%(r.t,r.score),loc='right',fontsize=8,color=accent)
        a.tick_params(labelsize=7)
    save(f,side)
f,ax=plt.subplots(1,2,figsize=(7.1,2.9),gridspec_kw={'width_ratios':[1,1.4]},layout='constrained')
age=d.drop_duplicates('playerId').age
ax[0].hist(age,bins=np.arange(17.5,46,2),color=teal,edgecolor='white')
ax[0].set(xlabel='Age at first appearance (years)',ylabel='Outfield players')
ax[0].grid(axis='y',color='#ddd')
C=d[['P','D','minutes','age','yellow','goals','assists']].corr('spearman')
C.to_csv(reports/'rho.csv')
lab=['Mean','Change','Minutes','Age','Card','Goals','Assists']
ax[1].imshow(C,cmap='BrBG',vmin=-1,vmax=1)
ax[1].set(xticks=range(7),yticks=range(7),xticklabels=lab,yticklabels=lab)
ax[1].tick_params(labelsize=7,axis='x',rotation=34)
for i in range(7):
    for j in range(7):ax[1].text(i,j,'1' if i==j else '%.2f'%C.iloc[i,j],ha='center',va='center',fontsize=7,color='white' if abs(C.iloc[i,j])>.6 else navy)
save(f,'profile')
f,axes=plt.subplots(1,3,figsize=(7,1.7),layout='constrained',sharey=True)
b=d.groupby('role')[['g','a','card']].sum().mul(1000).div(d.groupby('role').size(),axis=0)
b.to_csv(reports/'events_per_1000.csv')
for a,col,title in zip(axes,b,['Goals','Assists','Yellow flags']):
    v=b[col]
    a.barh(v.index,v,color=[navy,teal,accent],height=.48)
    a.set_title(title,loc='left',fontweight='bold',fontsize=9)
    a.set_xlim(0,v.max()*1.38)
    a.set_xticks([])
    for i,k in enumerate(v):a.text(k+.15,i,'%.2f'%k,va='center')
save(f,'rates')
f,ax=plt.subplots(1,2,figsize=(7,2.15),layout='constrained')
mo=pd.read_csv(reports/'models.csv')
al=mo[mo.setting.str.startswith('a')]
for a,y,title in zip(ax,['above90','top_change'],['Player windows above 90','Team rankings with a different leader set']):
    a.grid(axis='y',color='#ddd')
    a.set_title(title,loc='left',fontsize=9,fontweight='bold')
    x=al.setting.str[1:].astype(float)
    a.plot(x,al[y],'-o',color=navy,markersize=4)
    a.scatter(.25,al[y].iloc[2],s=40,color=accent,zorder=5)
    a.set(xticks=x,xlabel='Fuzzy weight',ylim=(-60,al[y].max()*1.18))
    for i,j in zip(x,al[y]):a.annotate(str(j),(i,j),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
save(f,'gain')
f,ax=plt.subplots(2,1,figsize=(6.9,3.3),height_ratios=[1,1.25],layout='constrained',sharex=True)
p=z[z.name=='Paulinho']
ax[0].bar(p.t,p.q,width=3.7,color='#b3c9cd',label='Window rank fraction')
ax[0].plot(p.t,p.P,'o-',c=navy,ms=3,label='Running mean')
ax[1].plot(p.t,p.base,'--',color=navy,label='Inverse mean')
ax[1].plot(p.t,p.score,'o-',c=accent,ms=4,label='Priority')
for i,a in enumerate(ax):
    a.grid(axis='y',color='#ddd')
    a.axvline(73,ls=':',color=navy)
    a.set(xlim=(1,83),ylim=(0,1.05 if i==0 else 100),xticks=list(range(5,71,5))+[73],ylabel=['Performance','Priority'][i])
    a.legend(ncol=2,frameon=False,loc='lower left',fontsize=8,bbox_to_anchor=(0,1))
ax[1].set_xlabel('Match minute')
save(f,'audit')
fig,ax=plt.subplots(figsize=(7.1,1.47))
ax.set(xlim=(0,100),ylim=(0,10))
ax.axis('off')
for i,(h,q) in enumerate([('Observe','Events to t\nActive players'),('Compare','Same-role rank\nHistory and change'),('Explain','Rule strengths\nBase and adjustment'),('Review','Team order\nAnalyst judgement')]):
    x=1+i*25
    ax.text(x,8,h,color=teal,fontsize=11,fontweight='bold')
    ax.plot([x,x+21],[7.1,7.1],color=navy)
    ax.text(x,6.3,q,va='top',fontsize=9,linespacing=1.4)
    if i<3:ax.annotate('',(x+24,7.1),(x+21,7.1),arrowprops=dict(arrowstyle='->',color=accent))
ax.annotate('',(1,1.6),(97,1.6),arrowprops=dict(arrowstyle='->',color=accent))
ax.text(50,.06,'Next five-minute checkpoint or replay of an earlier state',ha='center',fontsize=8)
save(fig,'cycle')
def show(frame):
    r=[]
    for k,b in frame.groupby('matchId'):
        r.append([k,len(b),b.score.mean(),b.critical.sum(),b.target.sum(),*[b['credit_'+x].sum() for x in ['score','base','current','no_trend','no_time']],b.paired_score.sum()])
    results=pd.DataFrame(r,columns=['id','n','mean','flags','exits','full','base','slice','noD','noT','chance'])
    results.to_csv(reports/'audit64.csv',index=False)
    return results
res=show(d)
print(res.sum())
print(res[res.id.isin(m[m.panel25].matchId)].sum())
print('boundary',len(d.query('score==90')),'spells',d.loc[d.lead_state if False else d.episode if 'episode' in d else d.critical,'minutes'].le(5).sum())
print('age',age.min(),age.max(),'elapsed',d.minutes.corr(d['sum'],method='spearman'),d.minutes.corr(d.P,method='spearman'))
print('exit',d.loc[d.target].groupby('matchId').size().size)
print('q',d.query('critical and minutes<=5').shape,d[d.critical].groupby('role').size())
print('empty',d.query('raw==0 and role=="Forward"').P.describe())
print('rules',d[['R01','R02','R03','R04','R05','R06','R07','R08a','R08b','R09','R10a','R10b','R11','R12','R13a','R13b','R14']].gt(0).sum())
print('case',z.query("name=='Paulinho' and t==70")[['P','D','q','modifier','R14','score']])
print('labels',m.label.str.split(',').str[0].str.len().max())
