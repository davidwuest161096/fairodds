"""FairOdds 5: chronological feature generation, model selection, live forecasts."""
from __future__ import annotations
import argparse, csv, io, json, math, os, re, time, unicodedata, warnings
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault("OMP_NUM_THREADS", "2")
from urllib.parse import urlparse
import numpy as np
import pandas as pd
import requests, joblib
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import log_loss

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; DATA.mkdir(exist_ok=True)
LEAGUES={'Bundesliga':'D1','2. Bundesliga':'D2','3. Liga':None,'DFB-Pokal':None,'Premier League':'E0','Serie A':'I1','La Liga':'SP1','Ligue 1':'F1','Champions League':None,'Europa League':None,'Conference League':None}
GER={'Bundesliga':'bl1','2. Bundesliga':'bl2','3. Liga':'bl3'}
ALIASES={'Germany Bundesliga':'Bundesliga','German Bundesliga':'Bundesliga','Germany 2. Bundesliga':'2. Bundesliga','Germany Bundesliga 2':'2. Bundesliga','Bundesliga 2':'2. Bundesliga','Germany 2nd Bundesliga':'2. Bundesliga','Germany 3. Liga':'3. Liga','German 3. Liga':'3. Liga','Germany DFB Pokal':'DFB-Pokal','DFB Pokal':'DFB-Pokal','England Premier League':'Premier League','English Premier League':'Premier League','Italy Serie A':'Serie A','Italian Serie A':'Serie A','Spain La Liga':'La Liga','Spanish La Liga':'La Liga','France Ligue 1':'Ligue 1','French Ligue 1':'Ligue 1','UEFA Champions League':'Champions League','UEFA Europa League':'Europa League','UEFA Conference League':'Conference League','UEFA Europa Conference League':'Conference League','Europa Conference League':'Conference League'}
def norm(s): return re.sub(r'[^a-z0-9]+',' ',unicodedata.normalize('NFKD',str(s).lower()).encode('ascii','ignore').decode()).strip()
LLOOK={norm(k):v for k,v in {**{k:k for k in LEAGUES},**ALIASES}.items()}
# Explicit aliases only: ambiguous names must not be joined by fuzzy matching.
TEAM_GROUPS=['bayern munich|bayern munchen|fc bayern munchen|bayern','borussia dortmund|dortmund|bvb','tsg hoffenheim|hoffenheim|tsg 1899 hoffenheim','rb leipzig|leipzig|rasenballsport leipzig','borussia monchengladbach|m gladbach|gladbach|monchengladbach','bayer leverkusen|leverkusen|bayer 04 leverkusen','eintracht frankfurt|frankfurt','vfb stuttgart|stuttgart','werder bremen|bremen|sv werder bremen','vfl wolfsburg|wolfsburg','sc freiburg|freiburg','mainz|mainz 05|fsv mainz 05|1 fsv mainz 05','augsburg|fc augsburg','union berlin|1 fc union berlin','koln|cologne|fc koln|1 fc koln','hamburg|hamburger sv|hamburg sv','st pauli|fc st pauli','bochum|vfl bochum','dusseldorf|fortuna dusseldorf','hertha|hertha berlin|hertha bsc','schalke|schalke 04|fc schalke 04','hannover|hannover 96','paderborn|sc paderborn|sc paderborn 07','karlsruhe|karlsruher sc','nurnberg|nuremberg|1 fc nurnberg','bielefeld|arminia bielefeld','braunschweig|eintracht braunschweig','magdeburg|1 fc magdeburg','darmstadt|darmstadt 98|sv darmstadt 98','kiel|holstein kiel','furth|greuther furth|spvgg greuther furth','kaiserslautern|1 fc kaiserslautern','elversberg|sv elversberg','preussen munster|munster|sc preussen munster','dresden|dynamo dresden|sg dynamo dresden','man united|manchester united|man utd','man city|manchester city','newcastle|newcastle united','wolves|wolverhampton|wolverhampton wanderers','tottenham|tottenham hotspur|spurs','brighton|brighton and hove albion|brighton hove albion','west ham|west ham united','nottingham forest|nott m forest|nottm forest','leeds|leeds united','sunderland|sunderland afc','bournemouth|afc bournemouth','paris sg|psg|paris saint germain','inter|inter milan|internazionale','milan|ac milan','roma|as roma','verona|hellas verona','real madrid|real madrid cf','ath madrid|atletico madrid|atletico de madrid','ath bilbao|athletic bilbao|athletic club','betis|real betis','sociedad|real sociedad','celta|celta vigo|rc celta','barcelona|fc barcelona','espanyol|rcd espanyol']
TEAM={norm(a):norm(group.split('|')[0]) for group in TEAM_GROUPS for a in group.split('|')}
def team(s): return TEAM.get(norm(s),norm(s))
def utc(s): return pd.to_datetime(s,utc=True,errors='coerce')
def now(): return pd.Timestamp.now(tz='UTC')
def num(x):
    try:
        v=float(x); return v if np.isfinite(v) else np.nan
    except (TypeError,ValueError): return np.nan

def prob(v):
    a=np.asarray(v,dtype=float)
    if a.shape!=(3,) or not np.isfinite(a).all() or (a<=0).any(): return None
    a=np.maximum(a,1e-8); return a/a.sum()
def odds_prob(v):
    a=np.asarray(v,dtype=float)
    if a.shape!=(3,) or not np.isfinite(a).all() or (a<=1).any(): return None
    q=1/a; lo,hi=0.,16.
    for _ in range(50):
        mid=(lo+hi)/2
        if np.sum(q**mid)>1: lo=mid
        else: hi=mid
    return prob(q**((lo+hi)/2))

def fetch(url,ttl=86400):
    import hashlib
    file=DATA/(hashlib.sha256(url.encode()).hexdigest()+'.cache')
    if file.exists() and time.time()-file.stat().st_mtime<ttl: return file.read_bytes(),False
    try:
        r=requests.get(url,timeout=(8,30),headers={'User-Agent':'FairOdds research/6.0'}); r.raise_for_status()
        if len(r.content)>40_000_000: raise ValueError('Datei zu gross')
        if not r.content: raise ValueError('Leere Antwort')
        # Do not replace good cache with an HTML error page.
        if r.content.lstrip().lower().startswith((b'<!doctype html',b'<html')): raise ValueError('HTML statt Daten')
        temp=file.with_suffix('.tmp'); temp.write_bytes(r.content); temp.replace(file)
        return r.content,False
    except Exception:
        if file.exists(): return file.read_bytes(),True
        raise

def season_year(t): return t.year if t.month>=7 else t.year-1

def read_csv(raw): return pd.read_csv(io.BytesIO(raw),encoding='utf-8-sig',encoding_errors='replace',on_bad_lines='skip',low_memory=False)

def football_rows(raw,league):
    df=read_csv(raw); rows=[]
    for r in df.to_dict('records'):
        date=pd.to_datetime(r.get('Date'),dayfirst=True,errors='coerce',utc=True)
        hg,ag=num(r.get('FTHG')),num(r.get('FTAG'))
        if pd.isna(date) or not np.isfinite([hg,ag]).all() or min(hg,ag)<0 or not isinstance(r.get('HomeTeam'),str) or not isinstance(r.get('AwayTeam'),str): continue
        # Historical pre-closing quote snapshot, not closing-line columns PSC*.
        market=odds_prob([num(r.get('PS'+k)) for k in 'HDA'])
        rows.append(dict(league=league,date=date.normalize(),home=r['HomeTeam'],away=r['AwayTeam'],hg=hg,ag=ag,market=market,hs=num(r.get('HS')),as_=num(r.get('AS')),hst=num(r.get('HST')),ast=num(r.get('AST')),xh=np.nan,xa=np.nan))
    return rows

def openliga(raw,league):
    out=[]; fixtures=[]
    for m in json.loads(raw):
        date=utc(m.get('matchDateTimeUTC')); h=(m.get('team1') or {}).get('teamName'); a=(m.get('team2') or {}).get('teamName'); rnd=(m.get('group') or {}).get('groupOrderID')
        if pd.isna(date) or not h or not a: continue
        fixtures.append(dict(league=league,kickoff=date,home=h,away=a,round=rnd,finished=m.get('matchIsFinished') is True,market=None))
        if m.get('matchIsFinished') is not True: continue
        final=[x for x in m.get('matchResults',[]) if x.get('resultTypeID')==2]
        if len(final)!=1: continue
        hg,ag=num(final[0].get('pointsTeam1')),num(final[0].get('pointsTeam2'))
        if np.isfinite([hg,ag]).all() and min(hg,ag)>=0: out.append(dict(league=league,date=date.normalize(),home=h,away=a,hg=hg,ag=ag,market=None,hs=np.nan,as_=np.nan,hst=np.nan,ast=np.nan,xh=np.nan,xa=np.nan))
    return out,fixtures

def xg_index(raw):
    d=defaultdict(list)
    for r in read_csv(raw).to_dict('records'):
        date=utc(r.get('match_date')); x,y=num(r.get('xg_home')),num(r.get('xg_away'))
        if pd.isna(date) or not np.isfinite([x,y]).all() or min(x,y)<0 or max(x,y)>15: continue
        key=(date.normalize(),team(r.get('home_team')),team(r.get('away_team')))
        d[key].append((num(r.get('home_score')),num(r.get('away_score')),x,y))
    return d

def merge_xg(rows,ix):
    for r in rows:
        matches=[(x,y) for hg,ag,x,y in ix.get((r['date'],team(r['home']),team(r['away'])),[]) if hg==r['hg'] and ag==r['ag']]
        if matches and len(set(matches))==1: r['xh'],r['xa']=matches[0]

class State:
    def __init__(self): self.t={}; self.pending=[]; self.total=0; self.gh=0.; self.ga=0.
    def get(self,name):
        k=team(name)
        if k not in self.t: self.t[k]={'elo':1500.,'last':None,'games':0,'history':deque(maxlen=20),'xg':deque(maxlen=20)}
        return self.t[k]
    def release(self,date):
        # Respect archive publication lag in historical and live prediction.
        remaining=[]
        for available,h,a,x,y in self.pending:
            if available<=date:
                self.get(h)['xg'].append((x,y)); self.get(a)['xg'].append((y,x))
            else: remaining.append((available,h,a,x,y))
        self.pending=remaining
    def features(self,h,a,date,market):
        self.release(date)
        def describe(t):
            g=t['history']; x=t['xg']; rest=min(60,(date-t['last']).days) if t['last'] is not None else np.nan
            def mean(arr,i):
                v=[r[i] for r in arr if np.isfinite(r[i])]; return float(np.mean(v)) if v else np.nan
            g5=list(g)[-5:]; g20=list(g)
            return [t['elo'],t['games'],rest,*[mean(g5,i) for i in range(5)],*[mean(g20,i) for i in range(5)],mean(x,0),mean(x,1),len(x)]
        h1,a1=describe(self.get(h)),describe(self.get(a))
        base=[self.gh/max(1,self.total),self.ga/max(1,self.total)]
        return np.array([*h1,*a1,h1[0]-a1[0],*base,* (market if market is not None else [np.nan]*3)],float)
    def update(self,r):
        h,a=self.get(r['home']),self.get(r['away']); g1,g2=r['hg'],r['ag']; score=1 if g1>g2 else .5 if g1==g2 else 0
        expected=1/(1+10**(-(h['elo']-a['elo']+65)/400)); delta=20*(score-expected)
        h['elo']+=delta; a['elo']-=delta
        for t,g,j,s,sh,st in [(h,g1,g2,score,r['hs'],r['hst']),(a,g2,g1,1-score,r['as_'],r['ast'])]:
            t['history'].append((g,j,s,sh,st)); t['games']+=1; t['last']=r['date']
        if np.isfinite([r['xh'],r['xa']]).all(): self.pending.append((r['date']+pd.Timedelta(days=31),r['home'],r['away'],r['xh'],r['xa']))
        self.total+=1; self.gh+=g1; self.ga+=g2

def feature_set(rows):
    state=State(); X=[]; y=[]; dates=[]
    # All matches on a day are predicted before any result of that day is consumed.
    for day,group in __import__('itertools').groupby(sorted(rows,key=lambda x:x['date']),key=lambda r:r['date']):
        group=list(group)
        for r in group:
            X.append(state.features(r['home'],r['away'],day,r['market'])); y.append(0 if r['hg']>r['ag'] else 1 if r['hg']==r['ag'] else 2); dates.append(day)
        for r in group: state.update(r)
    return np.array(X),np.array(y),np.array(dates),state

def factory(name):
    if name.startswith('Ensemble:'):
        w=float(name.split(':')[1])
        return VotingClassifier([('logit',factory('Logit:0.1')),('boost',factory('Boost:15'))],voting='soft',weights=[w,1-w])
    if name.startswith('Forest:'):
        return make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),RandomForestClassifier(n_estimators=100,max_depth=int(name.split(':')[1]),min_samples_leaf=15,random_state=42,n_jobs=2))
    if name.startswith('Logit'): return make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=float(name.split(':')[1]),max_iter=400))
    depth=int(name.split(':')[1]); return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=depth,min_samples_leaf=35,l2_regularization=2,random_state=42,early_stopping=False)

def metrics(y,p):
    one=np.eye(3)[y]; return {'logloss':float(log_loss(y,p,labels=[0,1,2])),'brier':float(np.mean(np.sum((p-one)**2,axis=1))),'rps':float(np.mean(np.sum((np.cumsum(p,axis=1)[:,:2]-np.cumsum(one,axis=1)[:,:2])**2,axis=1)/2)),'n':int(len(y))}

def predict_model(model,name,X):
    if name=='Marktreferenz': return X[:,-3:]
    return model.predict_proba(X)

def train(rows,target=None):
    ordered=sorted(rows,key=lambda x:x['date'])
    X,y,days,state=feature_set(ordered)
    if target is not None:
        keep=np.array([r['league']==target for r in ordered],bool)
        X,y,days=X[keep],y[keep],days[keep]
    if len(y)<(150 if target is not None else 300) or len(set(y))<3: return None
    # Split by distinct dates, not rows, with a truly later holdout.
    distinct=np.unique(days); d1=distinct[int(len(distinct)*.60)]; d2=distinct[int(len(distinct)*.80)]
    tr=days<d1; va=(days>=d1)&(days<d2); te=days>=d2
    # Two expanding-window validation folds. The last 20% remains untouched until selection.
    dv=distinct[int(len(distinct)*.70)]
    regimes={}
    for market in [False,True]:
        ok=np.isfinite(X[:,-3:]).all(axis=1) if market else np.ones(len(y),bool)
        Z=X.copy() if market else X[:,:-3].copy()
        a,b,c=tr&ok,va&ok,te&ok
        if min(a.sum(),b.sum(),c.sum())<(25 if target is not None else 50) or len(set(y[a]))<3 or len(set(y[a|b]))<3: continue
        candidates=['Logit:0.03','Logit:0.1','Logit:1','Logit:3','Boost:7','Boost:15','Boost:31','Forest:6','Forest:12','Ensemble:0.25','Ensemble:0.50','Ensemble:0.75']+(['Marktreferenz'] if market else [])
        folds=[(a,b&(days<dv)),((days<dv)&ok,b&(days>=dv))]
        if any(v.sum()<25 or len(set(y[u]))<3 for u,v in folds): folds=[(a,b)]
        scores={}
        for name in candidates:
            try:
                losses=[]; counts=[]
                for u,v in folds:
                    model=None if name=='Marktreferenz' else factory(name).fit(Z[u],y[u])
                    losses.append(metrics(y[v],predict_model(model,name,Z[v]))['logloss']); counts.append(int(v.sum()))
                scores[name]=round(float(np.average(losses,weights=counts)),12)
            except (ValueError,FloatingPointError):
                continue
        if not scores: continue
        best=min(scores,key=scores.get)
        # Holdout is reporting only, never used to pick parameters.
        frozen=None if best=='Marktreferenz' else factory(best).fit(Z[a|b],y[a|b])
        test=metrics(y[c],predict_model(frozen,best,Z[c]))
        baseline=metrics(y[c],Z[c,-3:]) if market else None
        live=None if best=='Marktreferenz' else factory(best).fit(Z[ok],y[ok])
        regimes[str(market)]={'name':best,'model':live,'test':test,'market_test':baseline,'validation':scores,'train_n':int(ok.sum()),'test_from':str(d2.date()),'validation_folds':len(folds)}
    return {'state':state,'regimes':regimes,'n':len(y),'xg_n':int(sum(np.isfinite([r['xh'],r['xa']]).all() for r in rows if target is None or r['league']==target)),'last':str(max(days).date())}

# FairOdds 6: optional providers. Secrets are read only in the server process.
# Only aggregate derived context is published. No credentials or raw player records are committed.
CUPS={'DFB-Pokal','Champions League','Europa League','Conference League'}
PITCH_COUNTRIES={'Bundesliga':'Germany','2. Bundesliga':'Germany','3. Liga':'Germany','DFB-Pokal':'Germany','Premier League':'England','Serie A':'Italy','La Liga':'Spain','Ligue 1':'France'}
APISPORT_IDS={'DFB-Pokal':81,'Champions League':2,'Europa League':3,'Conference League':848}
PITCH_NAMES={'DFB-Pokal':['dfb pokal','dfb cup','germany dfb pokal'],'Champions League':['champions league','uefa champions league'],'Europa League':['europa league','uefa europa league'],'Conference League':['conference league','uefa conference league','uefa europa conference league','europa conference league']}
PITCH_BASE='https://api.pitchapi.dev/v1'
PITCH_KEY='PITCHAPI_KEY'
SPORT_KEY='APISPORTS_KEY'

class OptionalFeed:
    def __init__(self, base, env, header, limit):
        self.base=base; self.key=os.getenv(env,'').strip(); self.header=header; self.limit=limit; self.used=0; self.stopped=False; self.deadline=time.monotonic()+240
    def get(self,path,params=None,ttl=0):
        if not self.key: raise ValueError('Kein optionaler API-Schlüssel')
        # Only PitchAPI explicitly permits redistribution of its returned data.
        # GitHub Actions caches of a public repository are not private storage.
        if self.base!='https://api.pitchapi.dev/v1': ttl=0
        import hashlib
        cache=DATA/('optional-'+hashlib.sha256((self.base+path+json.dumps(params or {},sort_keys=True)).encode()).hexdigest()+'.json')
        if ttl and cache.exists() and time.time()-cache.stat().st_mtime<ttl:
            return json.loads(cache.read_text(encoding='utf-8'))
        if self.stopped or self.used>=self.limit or time.monotonic()>self.deadline: raise RuntimeError('Abrufgrenze erreicht')
        self.used+=1
        try:
            r=requests.get(self.base+path,params=params or {},headers={self.header:self.key,'User-Agent':'FairOdds research/6.0'},timeout=(5,15),allow_redirects=False)
        except requests.RequestException:
            raise RuntimeError('Netzwerkfehler') from None
        if r.status_code in (401,429): self.stopped=True
        if r.status_code!=200: raise RuntimeError('HTTP '+str(r.status_code))
        j=r.json()
        if not isinstance(j,dict) or j.get('error') or j.get('errors') or j.get('success') is False:
            if isinstance(j,dict) and j.get('errors') and 'requests' in j['errors']: self.stopped=True
            raise RuntimeError('API meldet Datenlücke oder Tarifgrenze')
        # Never serialize headers or credentials. Cache only response data, not live injuries/lineups.
        if ttl: atomic_json(cache,j)
        return j

def pitch_data(j):
    if not isinstance(j.get('data'),dict): raise ValueError('PitchAPI Datenformat')
    return j['data']

def pitch_catalog(j):
    out={}; data=j.get('data'); leagues=data.get('leagues',[]) if isinstance(data,dict) else data if isinstance(data,list) else []
    for l in LEAGUES:
        names={norm(x) for x in PITCH_NAMES.get(l,[l])}
        want=PITCH_COUNTRIES.get(l)
        cand=[]
        for q in leagues:
            if not isinstance(q,dict) or norm(q.get('name')) not in names: continue
            country=q.get('country'); country=country.get('name') if isinstance(country,dict) else country
            if want and norm(country)!=norm(want): continue
            if not want and country and norm(country) not in ('europe','world','international','uefa'): continue
            if isinstance(q.get('id'),str) and re.fullmatch(r'l_[A-Za-z0-9]+',q['id']): cand.append(q['id'])
        if len(set(cand))==1: out[l]=cand[0]
    return out

def pitch_match(q,l):
    h=q.get('home_team') or {}; a=q.get('away_team') or {}; date=utc(q.get('time_utc')); mid=q.get('id')
    if not isinstance(mid,str) or not re.fullmatch(r'm_[A-Za-z0-9]+',mid) or pd.isna(date) or not h.get('name') or not a.get('name') or not h.get('id') or not a.get('id'): return None
    status=str(q.get('status','')).lower(); rnd=q.get('round_name',q.get('round')); rnd=rnd.get('name',rnd.get('number')) if isinstance(rnd,dict) else rnd
    if not isinstance(rnd,(str,int)): rnd=None
    # Cup total scores are not automatically 90-minute scores. Only explicit regulation scores qualify.
    if l in CUPS:
        # Do not infer the result from the documented final score, which may include extra time.
        gh,ga=np.nan,np.nan
    else: gh,ga=num(q.get('score_home')),num(q.get('score_away'))
    return dict(league=l,id=mid,home=h['name'],away=a['name'],hi=str(h['id']),ai=str(a['id']),kickoff=date,round=rnd,status=status,finished=status=='finished',market=None,hg=gh,ag=ga)

def pitch_shots(j,h,a):
    data=pitch_data(j); groups=data.get('periods',[]); shots=[]; seen=set()
    for group in groups:
        # Include regulation halves only. Unknown period names are not silently included.
        if norm(group.get('period')) not in ('firsthalf','secondhalf','first half','second half'): continue
        for s in group.get('shots',[]):
            if not s.get('id') or s['id'] in seen: continue
            seen.add(s['id']); shots.append(s)
    if not shots: return None
    totals={h:0.,a:0.}; counts={h:0,a:0}
    for s in shots:
        k=str(s.get('team_id')); x=num(s.get('expected_goals'))
        if k not in totals or s.get('is_own_goal') is True: continue
        if not np.isfinite(x) or not 0<=x<=1: return None
        totals[k]+=x; counts[k]+=1
    if min(counts.values())==0: return None
    return [totals[h],totals[a]] if max(totals.values())<=15 else None

def pitch_lineups(j):
    data=pitch_data(j); sides=[]
    for k in ('home','away'):
        side=data.get(k) or {}; starter=side.get('starters',side.get('starting_eleven',side.get('starting_xi',side.get('starting11',side.get('starting',[])))))
        if not isinstance(starter,list): return None
        ids=[]
        for x in starter:
            if not isinstance(x,dict): return None
            p=x.get('player') or x; ident=p.get('id',p.get('player_id'))
            if not isinstance(ident,str) or not re.fullmatch(r'p_[A-Za-z0-9]+',ident): return None
            ids.append(ident)
        if len(ids)!=11 or len(set(ids))!=11 or not isinstance(side.get('confirmed'),bool): return None
        sides.append({'ids':ids,'confirmed':side['confirmed']})
    return sides

def pitch_player_ratings(j):
    # Use documented stat keys, not localized labels; absent/malformed player ratings remain missing.
    data=j.get('data'); rows=data.get('players',[]) if isinstance(data,dict) else data if isinstance(data,list) else []
    out={}
    for r in rows:
        if not isinstance(r,dict): continue
        player=r.get('player') or {}; ident=player.get('id',r.get('player_id'))
        if not isinstance(ident,str) or not re.fullmatch(r'p_[A-Za-z0-9]+',ident): continue
        groups=r.get('stats',r.get('groups',r.get('statistics',[])))
        if not isinstance(groups,list): continue
        values={}
        for g in groups:
            if not isinstance(g,dict) or g.get('key')!='top_stats': continue
            for v in g.get('stats',g.get('items',g.get('statistics',[]))):
                if isinstance(v,dict) and v.get('type') in ('integer','double'):
                    values[v.get('key')]=num(v.get('value'))
        rating=values.get('rating',np.nan); mins=values.get('minutes_played',values.get('minutes',np.nan))
        if np.isfinite([rating,mins]).all() and 0<rating<=10 and 1<=mins<=120: out[ident]=(float(rating),float(mins))
    return out

def lineup_rating_vector(li,ratings):
    if not li: return [None,None]
    result=[]
    for side in li:
        vals=[ratings[i] for i in side['ids'] if i in ratings and ratings[i][1]>=180]
        # shrink less-observed individual ratings toward a neutral prior; this is a feature, not a fixed odds adjustment
        result.append(float(np.mean([v*n/(n+360) for v,n in vals])) if len(vals)>=7 else None)
    return result

def pitch_list(feed,l,id,year,ttl):
    data=pitch_data(feed.get('/leagues/'+id+'/matches',{'season':f'{year}/{year+1}','status':'all'},ttl=ttl))
    if not isinstance(data.get('matches'),list): raise ValueError('Keine Matchliste')
    return [m for q in data['matches'] if isinstance(q,dict) and (m:=pitch_match(q,l)) is not None]

def append_api_cups(rows,errors):
    # Free API-Football explicitly restricts seasons. The historical import does not request current-season data.
    f=OptionalFeed('https://v3.football.api-sports.io',SPORT_KEY,'x-apisports-key',12)
    if not f.key: return
    year=now().year
    for l,i in APISPORT_IDS.items():
        for season in range(year-4,year-1):
            try:
                j=f.get('/fixtures',{'league':i,'season':season,'status':'FT-AET-PEN'},ttl=30*86400)
                for q in j.get('response',[]):
                    if (q.get('league') or {}).get('id')!=i: continue
                    fi=q.get('fixture') or {}; st=(fi.get('status') or {}).get('short'); date=utc(fi.get('date')); te=q.get('teams') or {}; h=(te.get('home') or {}).get('name'); a=(te.get('away') or {}).get('name'); ft=(q.get('score') or {}).get('fulltime') or {}; gh,ga=num(ft.get('home')),num(ft.get('away'))
                    if st not in ('FT','AET','PEN') or pd.isna(date) or date>=now().normalize() or not h or not a or not np.isfinite([gh,ga]).all() or min(gh,ga)<0: continue
                    rows[l].append(dict(league=l,date=date.normalize(),home=h,away=a,hg=gh,ag=ga,market=None,hs=np.nan,as_=np.nan,hst=np.nan,ast=np.nan,xh=np.nan,xa=np.nan))
            except Exception as e: errors.append(f'{l} API-Football {season}: {type(e).__name__}')

def pitch_training(rows,errors):
    f=OptionalFeed(PITCH_BASE,PITCH_KEY,'X-API-KEY',300)
    if not f.key: return {},{}
    try: cat=pitch_catalog(f.get('/leagues',ttl=86400*7))
    except Exception as e: errors.append('PitchAPI Katalog: '+type(e).__name__); return {},{}
    current=season_year(now()); allm=[]
    for l in LEAGUES:
        if l not in cat: errors.append(l+': PitchAPI Wettbewerb nicht eindeutig gefunden'); continue
        for year in (current-1,current):
            try: allm.extend(pitch_list(f,l,cat[l],year,ttl=21600 if year==current else 7*86400))
            except Exception as e: errors.append(f'{l} PitchAPI {year}: {type(e).__name__}')
    # Exact canonical team/date/score match only, no fuzzy cross-competition joins.
    ix=defaultdict(list)
    for l,rr in rows.items():
        for r in rr: ix[(l,r['date'].date(),team(r['home']),team(r['away']))].append(r)
    pool=[]
    for m in allm:
        if not m['finished'] or m['kickoff']>=now().normalize(): continue
        if m['league'] not in CUPS and not np.isfinite([m['hg'],m['ag']]).all(): continue
        k=(m['league'],m['kickoff'].date(),team(m['home']),team(m['away'])); match=ix.get(k,[])
        if not match:
            if not np.isfinite([m['hg'],m['ag']]).all(): continue
            if m['league'] not in CUPS: continue
            if any(k2[0]==m['league'] and k2[1]==m['kickoff'].date() and (k2[2]==k[2] or k2[3]==k[3]) for k2 in ix): continue
            # Missing domestic market/shot statistics stay missing. Cup scores require explicit regulation fields.
            l=m['league']; r=dict(league=l,date=m['kickoff'].normalize(),home=m['home'],away=m['away'],hg=m['hg'],ag=m['ag'],market=None,hs=np.nan,as_=np.nan,hst=np.nan,ast=np.nan,xh=np.nan,xa=np.nan); rows[l].append(r); ix[k]=[r]; match=[r]
        if len(match)==1 and (m['league'] in CUPS or (match[0]['hg'],match[0]['ag'])==(m['hg'],m['ag'])): pool.append((m,match[0]))
    # Across all leagues, recent match samples; historical enrichment grows with cached data.
    # Limit new requests per daily run, while reusing all successfully cached detail files.
    count=defaultdict(int); pairs=[]
    for m,r in sorted(pool,key=lambda z:z[0]['kickoff'],reverse=True):
        if count[m['league']]>=180: continue
        count[m['league']]+=1; pairs.append((m,r))
    # Select evenly across leagues, rather than spending the full quota on the first league.
    by_l=defaultdict(list)
    for z in pairs: by_l[z[0]['league']].append(z)
    pairs=[by_l[l][i] for i in range(180) for l in LEAGUES if i<len(by_l[l])]
    records=[]; rating_records=[]; shot_n=defaultdict(int); line_n=defaultdict(int); rating_n=defaultdict(int); budget_stopped=False
    for m,r in pairs:
        if (f.used>=f.limit or time.monotonic()>f.deadline) and not budget_stopped: errors.append('PitchAPI: tägliches Trainingsbudget erreicht; weitere Details in späteren Läufen'); budget_stopped=True
        # Already cached records remain readable after the limit is reached.
        try:
            x=pitch_shots(f.get('/matches/'+m['id']+'/shots',ttl=180*86400),m['hi'],m['ai'])
            if x: r['xh'],r['xa']=x; shot_n[m['league']]+=1
        except Exception: pass
        try:
            li=pitch_lineups(f.get('/matches/'+m['id']+'/lineups',ttl=180*86400))
            if li and all(v['confirmed'] for v in li):
                records.append((m,r,li)); line_n[m['league']]+=1
        except Exception: pass
        try:
            rated=pitch_player_ratings(f.get('/matches/'+m['id']+'/players',ttl=180*86400))
            if rated: rating_records.append((m['kickoff'],rated)); rating_n[m['league']]+=1
        except Exception: pass
    # Individual values learned from past lineup performance, shrunk toward the team baseline.
    player={}; team_state={}; ratings_by_team=defaultdict(dict)
    for m,r,li in sorted(records,key=lambda z:z[0]['kickoff']):
        # Actual match data is used only for the current model after a conservative availability lag.
        if m['kickoff']>=now()-pd.Timedelta(days=2): continue
        diff=(r['xh']-r['xa']) if np.isfinite([r['xh'],r['xa']]).all() else r['hg']-r['ag']
        for side,sign,k in ((li[0],1,team(m['home'])),(li[1],-1,team(m['away']))):
            base,n=team_state.get(k,(0.,0)); residual=float(np.clip(sign*diff-base,-3,3)); team_state[k]=(0.9*base+0.1*sign*diff,n+1)
            for ident in side['ids']:
                v,c=player.get(ident,(0.,0)); player[ident]=(0.9*v+0.1*residual,c+1); ratings_by_team[k][ident]=ratings_by_team[k].get(ident,0)+1
    ratings={}
    for kick,values in sorted(rating_records,key=lambda z:z[0]):
        if kick>=now()-pd.Timedelta(days=2): continue
        for ident,(rating,minutes) in values.items():
            v,n=ratings.get(ident,(0.,0.)); w=min(1.,minutes/90)*.15
            ratings[ident]=(v*(1-w)+w*(rating-6.5),min(1800.,n+minutes))
    extra={'players':player,'player_ratings':ratings,'teams':dict(ratings_by_team),'counts':{l:{'pitch_xg':shot_n[l],'lineups':line_n[l],'player_matches':rating_n[l]} for l in LEAGUES},'catalog':cat}
    schedule={}
    for l in LEAGUES:
        ms=[m for m in allm if m['league']==l and season_year(m['kickoff'])==current and m['status'] in ('not_started','started','finished')]
        if ms and all(m['round'] is not None for m in ms):
            schedule[l]=[dict(league=l,kickoff=m['kickoff'],home=m['home'],away=m['away'],round=m['round'],finished=m['finished'],market=None) for m in ms]
    return extra,schedule

def lineup_vector(li,players):
    if not li: return [None,None,None,None]
    vals=[]
    for s in li:
        known=[players[x] for x in s['ids'] if x in players and players[x][1]>=3]
        if len(known)<7: vals.append(None)
        else: vals.append(float(np.mean([v*n/(n+8) for v,n in known])))
    return [*vals,int(li[0]['confirmed']),int(li[1]['confirmed'])]

def tw_injury_counts(errors):
    # The previously integrated open source covers only Premier League. Counts are not interpreted as zero on missing data.
    try:
        raw,stale=fetch('https://touchlinewire.com/api/v1/injuries',1800)
        j=json.loads(raw); data=j.get('data') if isinstance(j,dict) else None
        if isinstance(data,dict): data=data.get('injuries')
        if stale or not isinstance(data,list) or not data: return {}
        counts=defaultdict(set)
        for q in data:
            if not isinstance(q,dict) or not q.get('team'): continue
            ident=q.get('player_id') or q.get('name') or q.get('player_name');
            if ident: counts[team(q['team'])].add(str(ident))
        return {k:len(v) for k,v in counts.items()}
    except Exception: errors.append('Touchline Wire: Ausfälle nicht verfügbar'); return {}

def live_context(obj,fixtures,errors):
    f=OptionalFeed(PITCH_BASE,PITCH_KEY,'X-API-KEY',40); extra=obj.get('extra',{}); cat=extra.get('catalog',{}); t=now(); ctx={}
    injuries=tw_injury_counts(errors)
    pro=extra.get('pro_missing',{}) if extra.get('pro_at') and t-utc(extra['pro_at'])<=pd.Timedelta(hours=24) else {}
    for r in fixtures:
        k=archive_key(r['league'],r['kickoff'].date(),r['home'],r['away']); vals=pro.get(k,[None,None])
        if r['league']=='Premier League':
            vals=[x if x is not None else injuries.get(team(n)) for x,n in zip(vals,[r['home'],r['away']])]
        if any(x is not None for x in vals): ctx[k]=[None,None,None,None,*vals,None,None]
    if not f.key or not cat: return ctx
    for l,ident in cat.items():
        nearby=[r for r in fixtures if r['league']==l and t<r['kickoff']<=t+pd.Timedelta(hours=48)]
        if not nearby: continue
        try: ls=pitch_list(f,l,ident,season_year(t),ttl=0)
        except Exception: errors.append(l+': PitchAPI Aufstellungen nicht verfügbar'); continue
        for r in sorted(nearby,key=lambda r:r['kickoff']):
            candidates=[m for m in ls if m['status']=='not_started' and team(m['home'])==team(r['home']) and team(m['away'])==team(r['away']) and abs((m['kickoff']-r['kickoff']).total_seconds())<=3600]
            if len(candidates)!=1 or f.used>=f.limit: continue
            try:
                li=pitch_lineups(f.get('/matches/'+candidates[0]['id']+'/lineups'))
                if li and now()<r['kickoff']:
                    k=archive_key(l,r['kickoff'].date(),r['home'],r['away']); ctx[k]=lineup_vector(li,extra.get('players',{}))+ctx.get(k,[None]*8)[4:6]+lineup_rating_vector(li,extra.get('player_ratings',{}))
            except Exception: pass
    return ctx


# SportsAPI Pro optional free current-season feed: match-specific absence counts and regulation-time scores.
# Limit to one ordinary daily train, and at most 80 requests in that train. The provider enforces 100/day.
PRO_KEY='SPORTSAPIPRO_KEY'
PRO_IDS={'Bundesliga':35,'2. Bundesliga':44,'3. Liga':491,'DFB-Pokal':217,'Premier League':17,'Serie A':23,'La Liga':8,'Ligue 1':34,'Champions League':7,'Europa League':679,'Conference League':17015}

def pro_body(j):
    d=j.get('data',j)
    if not isinstance(d,dict): raise ValueError('SportsAPI Pro Datenformat')
    return d

def pro_event(e,l):
    te=e.get('tournament') or {}; ut=te.get('uniqueTournament') or {}
    if ut.get('id') is not None and str(ut.get('id'))!=str(PRO_IDS[l]): return None
    h=e.get('homeTeam') or {}; a=e.get('awayTeam') or {}; stamp=e.get('startTimestamp'); ident=e.get('id')
    if not isinstance(h,dict) or not isinstance(a,dict) or not h.get('name') or not a.get('name') or not isinstance(stamp,(int,float)) or not isinstance(ident,int): return None
    t=pd.to_datetime(stamp,unit='s',utc=True,errors='coerce'); st=(e.get('status') or {}).get('type'); rnd=e.get('roundInfo') or {}; rnd=rnd.get('name') or rnd.get('round')
    if pd.isna(t) or st not in ('finished','notstarted','inprogress'): return None
    hs=e.get('homeScore') or {}; aw=e.get('awayScore') or {}; gh=ga=np.nan
    if st=='finished' and isinstance(hs,dict) and isinstance(aw,dict):
        if l in CUPS:
            # Require explicit normal-time totals; no shootout or extra-time totals as labels.
            gh,ga=num(hs.get('normaltime')),num(aw.get('normaltime'))
        else: gh,ga=num(hs.get('normaltime',hs.get('current'))),num(aw.get('normaltime',aw.get('current')))
    return dict(league=l,id=ident,home=h['name'],away=a['name'],kickoff=t,round=rnd,status=st,finished=st=='finished',market=None,hg=gh,ag=ga)

def pro_missing(j):
    d=pro_body(j); result=[]
    for side in ('home','away'):
        v=d.get(side)
        if not isinstance(v,list) or not v: result.append(None); continue
        ids=set()
        for p in v:
            if not isinstance(p,dict): continue
            pl=p.get('player') or {}; ident=pl.get('id') or pl.get('name')
            if ident and p.get('type') in ('missing','doubtful'): ids.add(str(ident))
        result.append(len(ids) if ids else None)
    return result

def pro_training(rows,errors):
    f=OptionalFeed('https://api.sportsapipro.com/v2/football/api',PRO_KEY,'x-api-key',80)
    if not f.key: return {},{}
    t=now(); curr=season_year(t); events=[]; schedules={}; counts={}; all_upcoming=[]
    for l,ident in PRO_IDS.items():
        try:
            d=pro_body(f.get('/tournaments/'+str(ident)+'/seasons',ttl=7*86400)); seasons=d.get('seasons',[])
            # Only select explicitly matching current season; don't rely on ordering.
            choices=[x for x in seasons if str(x.get('year','')).replace(' ','') in (f'{str(curr)[-2:]}/{str(curr+1)[-2:]}',f'{curr}/{curr+1}',f'{curr}-{curr+1}') or f'{str(curr)[-2:]}/{str(curr+1)[-2:]}' in str(x.get('name',''))]
            if len(choices)!=1 or not isinstance(choices[0].get('id'),int): raise ValueError('Keine eindeutige Saison')
            base='/tournament/'+str(ident)+'/season/'+str(choices[0]['id'])+'/events/'
            for path in (('last/0','next/0','last/1','last/2') if l in CUPS else ('last/0','next/0')):
                d=pro_body(f.get(base+path)); e=d.get('events',[])
                if not isinstance(e,list): continue
                for q in e:
                    if isinstance(q,dict) and (m:=pro_event(q,l)) is not None: events.append(m)
            counts[l]=sum(m['league']==l for m in events)
        except Exception as e: errors.append(l+': SportsAPI Pro '+type(e).__name__)
    # Use these event rows for current cup outcomes and result settlement; do not override existing matching outcomes.
    for m in events:
        l=m['league']
        if m['finished'] and m['kickoff']<t.normalize() and np.isfinite([m['hg'],m['ag']]).all() and min(m['hg'],m['ag'])>=0:
            k=(m['kickoff'].date(),team(m['home']),team(m['away']))
            existing=[r for r in rows[l] if (r['date'].date(),team(r['home']),team(r['away']))==k]
            if not existing and l in CUPS:
                rows[l].append(dict(league=l,date=m['kickoff'].normalize(),home=m['home'],away=m['away'],hg=m['hg'],ag=m['ag'],market=None,hs=np.nan,as_=np.nan,hst=np.nan,ast=np.nan,xh=np.nan,xa=np.nan))
            elif any((r['hg'],r['ag'])!=(m['hg'],m['ag']) for r in existing): errors.append(l+': abweichendes Ergebnis; zusätzlicher Datensatz nicht übernommen')
        if m['status']=='notstarted' and t<m['kickoff']<=t+pd.Timedelta(hours=36): all_upcoming.append(m)
    missing={}; checked=set()
    for m in sorted(all_upcoming,key=lambda x:x['kickoff']):
        if f.used>=f.limit or m['id'] in checked: continue
        checked.add(m['id'])
        try:
            c=pro_missing(f.get('/match/'+str(m['id'])+'/missing-players'))
            if any(x is not None for x in c):
                k=archive_key(m['league'],m['kickoff'].date(),m['home'],m['away']); missing[k]=c
        except Exception: pass
    return {'pro_missing':missing,'pro_at':t.isoformat(),'pro_counts':counts},{}


def collect(years=10):
    current=season_year(now()); jobs=[]; errors=[]; rows=defaultdict(list); schedule={}
    for league,code in LEAGUES.items():
        if code:
            for year in range(current-years+1,current+1):
                sc=f'{year%100:02}{(year+1)%100:02}'; jobs.append((league,'csv',year,f'https://www.football-data.co.uk/mmz4281/{sc}/{code}.csv'))
        if league in GER:
            for year in (range(current-years+1,current+1) if league=='3. Liga' else [current]): jobs.append((league,'ol',year,f'https://api.openligadb.de/getmatchdata/{GER[league]}/{year}'))
    def one(j):
        l,k,y,url=j
        try:
            raw,stale=fetch(url,21600 if y==current else 30*86400)
            rr,fx=(football_rows(raw,l),[]) if k=='csv' else openliga(raw,l)
            return j,rr,fx,'Cache veraltet' if stale else None
        except Exception as e: return j,[],[],type(e).__name__
    with ThreadPoolExecutor(max_workers=4) as ex:
        for (l,k,y,url),rr,fx,err in ex.map(one,jobs):
            rows[l]+=(rr if k=='csv' or l=='3. Liga' else [])
            if fx and y==current: schedule[l]=fx
            if err: errors.append(f'{l} {y} {k}: {err}')
    try:
        raw,stale=fetch('https://raw.githubusercontent.com/ddzyx/xgmind-football-xg-dataset/main/data/european_football_xg_matches.csv',86400); ix=xg_index(raw)
        if not ix: raise ValueError('keine xG-Zeilen')
        if stale: errors.append('xG: veralteter Cache')
    except Exception as e: ix={}; errors.append('xG: '+type(e).__name__)
    for l,rr in rows.items():
        # Prefer football-data records, retain OL records only when exact team/date keys agree or no matching CSV day exists.
        rr=[r for r in rr if r['date']<now().normalize()]
        seen={};
        for r in rr:
            key=(r['date'],team(r['home']),team(r['away']))
            if key not in seen: seen[key]=r
        # For D1/D2 never add potentially duplicate OL results; OL is only used for schedule.
        rows[l]=[r for r in seen.values()]
        merge_xg(rows[l],ix)
    append_api_cups(rows,errors)
    pro_extra,_=pro_training(rows,errors)
    extra,pitch_schedule=pitch_training(rows,errors)
    extra.update(pro_extra)
    for l,rr in rows.items():
        unique={}
        for r in rr: unique.setdefault((r['date'],team(r['home']),team(r['away'])),r)
        rows[l]=list(unique.values())
    for l,fx in pitch_schedule.items():
        if l not in GER and fx: schedule[l]=fx
    return rows,schedule,errors,extra

def refresh_training(years=10):
    rows,schedules,errors,extra=collect(years); old={}
    path=DATA/'models.joblib'
    if path.exists(): old=joblib.load(path).get('models',{})
    models={}
    for l,rr in rows.items():
        print(f'{l}: {len(rr)} Spiele',flush=True)
        try:
            # Never replace a complete archive by a much smaller partial fetch.
            if l in old and (len(rr)<old[l]['n'] or (rr and str(max(r['date'] for r in rr).date())<old[l]['last'])): raise ValueError('unvollständiger Datenabruf')
            if l in CUPS:
                # Domestic and other cup results are used as chronological strength context,
                # but only matches from this competition are training targets.
                context=[r for rr2 in rows.values() for r in rr2]
                m=train(context,target=l)
            else: m=train(rr)
            if m and m['regimes']: models[l]=m
        except Exception as e: errors.append(f'{l}: Training {type(e).__name__}')
    for l,m in old.items(): models.setdefault(l,m)
    obj={'models':models,'schedule':schedules,'errors':errors,'trained':now().isoformat(),'results':recent_results(rows),'extra':extra}
    temp=path.with_suffix('.tmp'); joblib.dump(obj,temp); temp.replace(path)
    return obj

def live_feed():
    raw,stale=fetch('https://tipsaudit.com/api/v1/predictions',300); obj=json.loads(raw); out=[]
    if not isinstance(obj.get('predictions'),list): raise ValueError('Unerwartetes TipsAudit-Format')
    for r in obj['predictions']:
        l=LLOOK.get(norm(r.get('league'))); t=utc(r.get('kickoff_utc')); h=r.get('home'); a=r.get('away')
        if not l or pd.isna(t) or not h or not a: continue
        p=prob([num((r.get('fair_probabilities') or {}).get(k)) for k in ('home','draw','away')]);
        if p is None: p=prob([1/num((r.get('fair_odds') or {}).get(k)) if num((r.get('fair_odds') or {}).get(k))>1 else np.nan for k in ('home','draw','away')])
        out.append(dict(league=l,kickoff=t,home=h,away=a,market=p,round=None,finished=False))
    return out,stale

def select_fixtures(feed,schedule,t):
    allrows=[]
    for l in LEAGUES:
        f=[r for r in feed if r['league']==l and r['kickoff']>t]
        official=schedule.get(l,[])
        if official:
            unplayed=[r for r in official if not r['finished'] and r['kickoff']>t]
            for r in unplayed:
                candidates=[s for s in f if team(s['home'])==team(r['home']) and team(s['away'])==team(r['away']) and abs((s['kickoff']-r['kickoff']).total_seconds())<21600]
                r=r.copy(); r['market']=candidates[0]['market'] if len(candidates)==1 else None; r['official']=True; allrows.append(r)
            # Retain unmatched feed rows only if no matching official team/date pair; flag them.
            for r in f:
                if not any(team(s['home'])==team(r['home']) and team(s['away'])==team(r['away']) and abs((s['kickoff']-r['kickoff']).total_seconds())<21600 for s in unplayed):
                    # avoid duplicates on same kickoff when alias not known; no speculative joins.
                    pass
        else: allrows.extend({**r,'official':False} for r in f)
    # Identify official round from earliest active or future fixture, otherwise time grouping.
    for l in LEAGUES:
        group=sorted([r for r in allrows if r['league']==l],key=lambda r:r['kickoff']); seen=set(); first=None; last=None
        if schedule.get(l):
            active=[r for r in schedule[l] if not r['finished'] and t-pd.Timedelta(hours=4)<r['kickoff']<=t]
            rnd=(min(active,key=lambda r:r['kickoff']) if active else group[0])['round'] if (active or group) else None
            for r in group: r['current']=r['round']==rnd
        else:
            cut=False
            for r in group:
                h,a=team(r['home']),team(r['away']); k=r['kickoff']
                if first is None: first=k
                if last is not None and (k-last>pd.Timedelta(hours=36) or k-first>pd.Timedelta(days=5) or h in seen or a in seen): cut=True
                r['current']=not cut; seen.update([h,a]); last=k
    return sorted(allrows,key=lambda r:r['kickoff'])

def forecast(obj):
    errors=list(obj.get('errors',[])); t=now()
    try: feed,stale=live_feed(); errors+=['TipsAudit: Cache veraltet'] if stale else []
    except Exception as e: feed=[]; stale=True; errors.append('TipsAudit: '+type(e).__name__)
    # Refresh the German official fixtures independently from model training.
    schedule=dict(obj.get('schedule',{}))
    for l,code in GER.items():
        try:
            raw,s=fetch(f'https://api.openligadb.de/getmatchdata/{code}/{season_year(t)}',1800); _,fx=openliga(raw,l)
            if fx: schedule[l]=fx
            if s: errors.append(l+': Spielplan veraltet')
        except Exception: errors.append(l+': Spielplan nicht erreichbar')
    fixtures=select_fixtures(feed,schedule,t); rows=[]
    context=live_context(obj,fixtures,errors)
    for r in fixtures:
        m=obj.get('models',{}).get(r['league']); p=r['market'] if not stale else None; market=p; shadow=None; source='Marktreferenz (Rückfall)' if p is not None else 'Keine ausreichenden Daten'
        if m:
            state=m['state']; known=all(state.get(r[k])['games']>=5 for k in ('home','away'))
            mode=m['regimes'].get(str(p is not None)) if known else None
            no_market=m['regimes'].get('False') if known else None
            if no_market:
                sx=state.features(r['home'],r['away'],t.normalize(),None)[None,:-3]
                shadow=prob(predict_model(no_market['model'],no_market['name'],sx)[0])
            if mode:
                x=state.features(r['home'],r['away'],t.normalize(),p)[None,:]
                if p is None: x=x[:,:-3]
                q=prob(predict_model(mode['model'],mode['name'],x)[0])
                if q is not None: p=q; source='Automatische Auswahl: '+mode['name']
            elif p is None and shadow is not None: p=shadow; source='Validiertes Modell ohne Marktdaten'
        rows.append(dict(league=r['league'],home=r['home'],away=r['away'],kickoff=r['kickoff'].isoformat(),round=r['round'],official=r['official'],current=r['current'],p=p.tolist() if p is not None else None,market=market.tolist() if market is not None and not stale else None,shadow=shadow.tolist() if shadow is not None else None,context=context.get(archive_key(r['league'],r['kickoff'].date(),r['home'],r['away']),[None]*6),source=source))
    report={l:{'n':m['n'],'xg_n':m['xg_n'],'last':m['last'],'regimes':{k:{kk:vv for kk,vv in v.items() if kk!='model'} for k,v in m['regimes'].items()}} for l,m in obj.get('models',{}).items()}
    finished_at=now()
    rows=[r for r in rows if utc(r['kickoff'])>finished_at]
    return {'updated':finished_at.isoformat(),'trained':obj.get('trained'),'rows':rows,'report':report,'errors':errors,'market_stale':stale,'extra_coverage':obj.get('extra',{}).get('counts',{}),'optional_status':{'pitch':bool(os.getenv(PITCH_KEY)), 'cup':bool(os.getenv(SPORT_KEY)),'injury':bool(os.getenv(PRO_KEY))}}

def json_scalar(x):
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,pd.Timestamp): return x.isoformat()
    raise TypeError(f'Unsupported JSON type: {type(x).__name__}')

def atomic_json(dest,payload):
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,default=json_scalar,separators=(',',':')),encoding='utf-8')
    tmp.replace(dest)

def archive_key(league,day,home,away):
    return '|'.join((league,str(day),team(home),team(away)))

def recent_results(rows):
    # Only actual final results from the historical league feeds. Conflicts are not settled.
    out={}; ambiguous=set(); limit=now().normalize()-pd.Timedelta(days=90)
    for l,rr in rows.items():
        for r in rr:
            if r['date']<limit: continue
            k=archive_key(l,r['date'].date(),r['home'],r['away'])
            y=0 if r['hg']>r['ag'] else 1 if r['hg']==r['ag'] else 2
            if k in out and out[k]!=y: ambiguous.add(k)
            out[k]=y
    return {k:v for k,v in out.items() if k not in ambiguous}


# Prospective calibration: learn from frozen forecasts, never from retrospectively reconstructed context.
def calibration_features(e):
    base=prob(e.get('base',e.get('p'))); market=prob(e.get('market')); shadow=prob(e.get('shadow'))
    if base is None: return None
    arr=[]
    for p in (base,market,shadow): arr.extend(np.log(p).tolist() if p is not None else [np.nan]*3)
    raw=e.get('context',[None]*8)
    arr.extend([num(x) for x in (raw+[None]*8)[:8]] if isinstance(raw,list) and len(raw) in (6,8) else [np.nan]*8)
    arr.extend([int(e.get('league')==l) for l in LEAGUES])
    return np.array(arr,float)

def calib_model(c):
    return make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=c,max_iter=400))

def learn_live(entries,t):
    # Models per horizon and per available information pattern. Data from a later kickoff must never train an earlier forecast.
    es=[e for e in entries.values() if 'y' in e and e.get('base') is not None and calibration_features(e) is not None and utc(e.get('settled'))<t]
    out={}; summary={}
    for horizon in ('early','late'):
        for market_ok in (False,True):
            key=horizon+(' / Markt' if market_ok else ' / ohne Markt')
            group=sorted([e for e in es if e.get('horizon','early')==horizon and (prob(e.get('market')) is not None)==market_ok],key=lambda e:utc(e['captured']))
            n=len(group); summary[key]={'n':n,'active':False}
            if n<150: continue
            # Time splits with a two-day purge at each boundary; settlement timestamp also enforced.
            v=utc(group[int(n*.6)]['captured']); test=utc(group[int(n*.8)]['captured']);
            tr=[e for e in group if utc(e['settled'])<v-pd.Timedelta(days=2)]
            va=[e for e in group if v<=utc(e['captured'])<test and utc(e['settled'])<test-pd.Timedelta(days=2)]
            te=[e for e in group if utc(e['captured'])>=test]
            if min(len(tr),len(va),len(te))<25 or len(set(e['y'] for e in tr))<3: continue
            def xy(g): return np.array([calibration_features(e) for e in g]),np.array([e['y'] for e in g],int)
            X,Y=xy(tr); V,Yv=xy(va); T,Yt=xy(te)
            base_v=np.array([e['base'] for e in va]); base_t=np.array([e['base'] for e in te]); candidates={'Basis':metrics(Yv,base_v)['logloss']}
            if market_ok: candidates['Markt']=metrics(Yv,np.array([e['market'] for e in va]))['logloss']
            for c in (.01,.05,.2,1.):
                model=calib_model(c).fit(X,Y); candidates[str(c)]=metrics(Yv,model.predict_proba(V))['logloss']
            best=min(candidates,key=candidates.get); base_loss=metrics(Yt,base_t)['logloss']
            summary[key].update({'selection':best,'validation':candidates,'test_base':base_loss,'test_n':len(te)})
            if best=='Basis' or candidates[best]>candidates['Basis']-.005: continue
            if best=='Markt': p=np.array([e['market'] for e in te]); model=None
            else:
                A,B=xy(tr+va); frozen=calib_model(float(best)).fit(A,B); p=frozen.predict_proba(T); model=calib_model(float(best)).fit(*xy(group))
            test_loss=metrics(Yt,p)['logloss']; summary[key]['test_selected']=test_loss
            # Deployment gate uses the holdout; its score is therefore a gate, not a fully independent final performance claim.
            if test_loss>=base_loss: continue
            summary[key]['active']=True; out[(horizon,market_ok)]=(best,model)
    return out,summary

def horizon_at(t,k):
    delta=(k-t).total_seconds()/60
    return 'late' if 5<=delta<60 else 'early' if 60<=delta<=1440 else None

def apply_live_learning(payload,arc):
    t=utc(payload['updated']); entries=arc['predictions']; models,summary=learn_live(entries,t)
    for r in payload['rows']:
        r['base']=r.get('p'); horizon=horizon_at(t,utc(r['kickoff']))
        if horizon is None or r['base'] is None: continue
        candidate=models.get((horizon,prob(r.get('market')) is not None)); x=calibration_features(r)
        if not candidate or x is None: continue
        name,model=candidate
        p=prob(r.get('market')) if name=='Markt' else prob(model.predict_proba(x[None,:])[0])
        if p is not None: r['p']=p.tolist(); r['source']='Adaptives Live-Modell ('+horizon+')'
    payload['calibration']=summary
    return payload


ARCHIVE=ROOT/'state'/'history.json'
def update_archive(payload,results,path=ARCHIVE):
    # The first available forecast in the 1–24 h window is frozen; no retrospective replacement.
    arc=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'version':1,'source_attribution':'https://tipsaudit.com/ ; https://football-data.co.uk/ ; https://www.openligadb.de/ ; https://pitchapi.dev/ ; https://www.api-football.com/ ; https://sportsapipro.com/ ; https://touchlinewire.com/','predictions':{},'training':{}}
    if arc.get('version')!=1: raise ValueError('Unbekannte Archivversion')
    arc['source_attribution']='https://tipsaudit.com/ ; https://football-data.co.uk/ ; https://www.openligadb.de/ ; https://pitchapi.dev/ ; https://www.api-football.com/ ; https://sportsapipro.com/ ; https://touchlinewire.com/'
    t=utc(payload['updated']); entries=arc['predictions']; history=arc['training']
    try: payload=apply_live_learning(payload,arc)
    except (ValueError,TypeError,FloatingPointError):
        payload['calibration']={}; payload.setdefault('errors',[]).append('Live-Kalibrierung derzeit nicht auswertbar')
    for r in payload['rows']:
        kick=utc(r['kickoff'])
        if pd.isna(kick): continue
        horizon=horizon_at(t,kick)
        if horizon is None or payload.get('market_stale'): continue
        p=prob(r.get('p'))
        if p is None: continue
        base_key=archive_key(r['league'],kick.date(),r['home'],r['away'])
        k=base_key if horizon=='early' else base_key+'|late'
        if k in entries: continue
        market=prob(r.get('market'))
        entries[k]={'league':r['league'],'home':r['home'],'away':r['away'],'kickoff':kick.isoformat(),'captured':t.isoformat(),'p':p.tolist(),'market':market.tolist() if market is not None else None,'source':r['source'],'trained':payload.get('trained'),'base':r.get('base',r.get('p')),'shadow':r.get('shadow'),'context':r.get('context',[None]*8),'horizon':horizon,'result_key':base_key}
    for k,e in entries.items():
        result_key=e.get('result_key',k)
        if 'y' not in e and result_key in results and t>=utc(e['kickoff'])+pd.Timedelta(hours=3):
            e['y']=int(results[result_key]); e['settled']=t.isoformat()
    trained=payload.get('trained')
    if trained and trained not in history:
        history[trained]={l:{'n':r['n'],'xg_n':r['xg_n'],'regimes':{k:{'name':v['name'],'test':v['test'],'market_test':v.get('market_test'),'test_from':v.get('test_from'),'validation':v['validation'],'validation_folds':v.get('validation_folds',1)} for k,v in r['regimes'].items()}} for l,r in payload['report'].items()}
    # Avoid unnecessary commits if nothing changes, and never write model weights or raw source files.
    encoded=json.dumps(arc,ensure_ascii=False,allow_nan=False,default=json_scalar,separators=(',',':'))
    if not path.exists() or path.read_text(encoding='utf-8')!=encoded: atomic_json(path,arc)
    live={}
    for l in LEAGUES:
        all_e=[e for e in entries.values() if e['league']==l and e.get('horizon','early')=='early']; done=sorted([e for e in all_e if 'y' in e],key=lambda e:e['kickoff']); paired=[e for e in done if e.get('market') is not None]
        def score(es,key): return metrics(np.asarray([e['y'] for e in es],int),np.asarray([e[key] for e in es],float)) if es else None
        live[l]={'captured':len(all_e),'settled':len(done),'paired':len(paired),'model':score(done,'p'),'paired_model':score(paired,'p'),'paired_market':score(paired,'market'),'first':done[0]['kickoff'] if done else None,'last':done[-1]['kickoff'] if done else None}
        curve=[]
        # Non-overlapping evaluation is not claimed: each displayed point is a cumulative mean on matched games.
        for end in range(10,len(paired)+1,10):
            group=paired[:end]; curve.append({'n':end,'model':score(group,'p')['logloss'],'market':score(group,'market')['logloss']})
        if paired and (not curve or curve[-1]['n']!=len(paired)):
            curve.append({'n':len(paired),'model':score(paired,'p')['logloss'],'market':score(paired,'market')['logloss']})
        live[l]['curve']=curve[-120:]
    payload['late_report']={l:{'captured':sum(e['league']==l and e.get('horizon')=='late' for e in entries.values()),'settled':sum(e['league']==l and e.get('horizon')=='late' and 'y' in e for e in entries.values())} for l in LEAGUES}
    payload['live_report']=live
    payload['training_history']=[{'trained':stamp,'leagues':history[stamp]} for stamp in sorted(history)[-90:]]
    # No raw market probabilities in the website payload: it still displays one final prognosis.
    for r in payload['rows']:
        r['context_status']={'lineup': 'bestätigt' if r.get('context',[None]*6)[2:4]==[1,1] else 'prognostiziert/teilweise' if any(x is not None for x in r.get('context',[None]*6)[2:4]) else 'nicht verfügbar','injuries':any(x is not None for x in r.get('context',[None]*6)[4:6])}
        for key in ('market','shadow','base','context'): r.pop(key,None)
    return payload

def publish(obj):
    payload=update_archive(forecast(obj),obj.get('results',{}))
    atomic_json(ROOT/'site'/'data.json',payload)

def load():
    p=DATA/'models.joblib'; return joblib.load(p) if p.exists() else {'models':{},'schedule':{},'errors':['Noch kein Modell trainiert']}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=['train','refresh','serve']); parser.add_argument('--years',type=int,default=10); args=parser.parse_args()
    if args.action=='train': publish(refresh_training(args.years))
    elif args.action=='refresh': publish(load())
    else:
        import threading, webbrowser
        from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
        def loop():
            last=0; obj=load()
            while True:
                try:
                    if time.monotonic()-last>=21600 or not last:
                        obj=refresh_training(args.years); last=time.monotonic()
                    publish(obj)
                except Exception as e: print('Aktualisierung:',type(e).__name__,flush=True)
                time.sleep(300)
        threading.Thread(target=loop,daemon=True).start()
        # Serve only website files, never training artifacts or API keys.
        import functools
        handler=functools.partial(SimpleHTTPRequestHandler,directory=str(ROOT/'site'))
        server=ThreadingHTTPServer(('127.0.0.1',8765),handler); webbrowser.open('http://127.0.0.1:8765'); print('http://127.0.0.1:8765'); server.serve_forever()
if __name__=='__main__': main()
