"""Batch evaluation of the unmodified v2 membership arrays and rule objects."""
from common import *
import skfuzzy as fuzz
from skfuzzy.control import ControlSystem
from skfuzzy.control.controlsystem import _interp_universe_fast
from functools import lru_cache

from fuzzy_system import rules

def configure():
    global engine,variables,labels,domains,terms,cons,inputs,order,system
    if 'engine' in globals():return
    engine=rules
    system=next(o for o in vars(engine).values() if isinstance(o,ControlSystem))
    variables={v.label:v for v in system.antecedents}
    order=[r.label for r in engine.rules]
    labels=[r.consequent[0].term.label for r in engine.rules]
    domains=next(iter(system.consequents))
    terms=list(dict.fromkeys(labels))
    cons=[domains[x].mf for x in terms]
    inputs=list(variables)
    assert len(order)==17 and len(inputs)==10

def role_map():
    return {'GK': 'Goleiro', 'DF': 'Defensor', 'MD': 'Meio-campista', 'FW': 'Atacante'}

def sample(frame):
    f=frame
    role=role_map()
    return np.stack([f.P,f.D,f.yellow,f.minutes,f.age,f.goals,f.assists,*[f.role.eq(role[k]).astype(int) for k in ['DF','FW','MD']]],axis=1).astype(float)

@lru_cache(maxsize=70000)
def centroid(h):
    if not any(h):return 0.0
    u=domains.universe
    cuts=[_interp_universe_fast(u,m,a) for a,m in zip(h,cons) if a>0]
    x=np.union1d(u,np.concatenate(cuts))
    output=np.zeros(len(x))
    for a,m in zip(h,cons):
        if a>0:np.maximum(output,np.minimum(a,np.interp(x,u,m)),out=output)
    return fuzz.defuzz(x,output,'centroid')

FIRING_EPS = 1e-9


def _mamdani(X,drop=()):
    configure()
    assert np.isfinite(X).all()
    acts={}
    for label,val in zip(['P','Momentum','Card','Min','Age','Goals','Assists','is_Def','is_For','is_Mid'],X.T):
        term=next(t for t in variables.values() if t.label.startswith(label))
        if label=='Min':val=val.clip(0,100)
        if label=='Age':val=val.clip(15,45)
        if label in ['Goals','Assists']:val=val.clip(0,10)
        for name,sub in term.terms.items():
            acts[term.label,name]=np.interp(val,term.universe,sub.mf)
    def evaluate(t):
        if hasattr(t,'mf'):return acts[t.parent.label,t.label]
        return {'and':np.minimum,'or':np.maximum}[t.kind](evaluate(t.term1),evaluate(t.term2))
    fires=np.stack([evaluate(r.antecedent) for r in engine.rules],axis=1)
    for i,r in enumerate(engine.rules):
        if any(x in str(r.antecedent) for x in drop):fires[:,i]=0
    fires[fires <= FIRING_EPS] = 0.0
    heights=np.stack([fires[:,[i for i,x in enumerate(labels) if x==l]].max(axis=1) for l in terms],axis=1)
    mod=np.fromiter((centroid(tuple(row)) for row in heights),float)
    score=np.clip(100*(1-X[:,0])+engine.ALPHA*mod,0,100)
    return score,mod,fires

def calculate(X, drop=(), *, trace=False):
    """Keep a booked defender's modifier at least as high as without R04."""
    X = np.asarray(X, dtype=float)
    score, mod, fires = _mamdani(X, drop)
    booked = (X[:, 2] == 1) & (X[:, 7] == 1)
    guarded = np.zeros(len(X), dtype=bool)
    if booked.any():
        neutral = X[booked].copy()
        neutral[:, 2] = 0
        _, alternative, _ = _mamdani(neutral, drop)
        guarded[booked] = alternative > mod[booked]
        mod[booked] = np.maximum(mod[booked], alternative)
        score[booked] = np.clip(100 * (1 - X[booked, 0]) + engine.ALPHA * mod[booked], 0, 100)
    if trace:
        return score, mod, fires, guarded
    return score, mod, fires
