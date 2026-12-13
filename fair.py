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
from sklearn.ensemble import HistGradientBoostingClassifier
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
        r=requests.get(url,timeout=(8,30),headers={'User-Agent':'FairOdds research/5.0'}); r.raise_for_status()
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
    if name.startswith('Logit'): return make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=float(name.split(':')[1]),max_iter=400))
    depth=int(name.split(':')[1]); return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=depth,min_samples_leaf=35,l2_regularization=2,random_state=42,early_stopping=False)

def metrics(y,p):
    one=np.eye(3)[y]; return {'logloss':float(log_loss(y,p,labels=[0,1,2])),'brier':float(np.mean(np.sum((p-one)**2,axis=1))),'rps':float(np.mean(np.sum((np.cumsum(p,axis=1)[:,:2]-np.cumsum(one,axis=1)[:,:2])**2,axis=1)/2)),'n':int(len(y))}

def predict_model(model,name,X):
    if name=='Marktreferenz': return X[:,-3:]
    return model.predict_proba(X)

def train(rows):
    X,y,days,state=feature_set(rows)
    if len(y)<300 or len(set(y))<3: return None
    # Split by distinct dates, not rows, with a truly later holdout.
    distinct=np.unique(days); d1=distinct[int(len(distinct)*.60)]; d2=distinct[int(len(distinct)*.80)]
    tr=days<d1; va=(days>=d1)&(days<d2); te=days>=d2
    regimes={}
    for market in [False,True]:
        ok=np.isfinite(X[:,-3:]).all(axis=1) if market else np.ones(len(y),bool)
        Z=X.copy() if market else X[:,:-3].copy()
        a,b,c=tr&ok,va&ok,te&ok
        if min(a.sum(),b.sum(),c.sum())<50 or len(set(y[a]))<3 or len(set(y[a|b]))<3: continue
        candidates=['Logit:0.1','Logit:1','Boost:7','Boost:15']+(['Marktreferenz'] if market else [])
        scores={}
        for name in candidates:
            model=None if name=='Marktreferenz' else factory(name).fit(Z[a],y[a])
            scores[name]=metrics(y[b],predict_model(model,name,Z[b]))['logloss']
        best=min(scores,key=scores.get)
        # Holdout is reporting only, never used to pick parameters.
        frozen=None if best=='Marktreferenz' else factory(best).fit(Z[a|b],y[a|b])
        test=metrics(y[c],predict_model(frozen,best,Z[c]))
        baseline=metrics(y[c],Z[c,-3:]) if market else None
        live=None if best=='Marktreferenz' else factory(best).fit(Z[ok],y[ok])
        regimes[str(market)]={'name':best,'model':live,'test':test,'market_test':baseline,'validation':scores,'train_n':int(ok.sum()),'test_from':str(d2.date())}
    return {'state':state,'regimes':regimes,'n':len(y),'xg_n':int(sum(np.isfinite([r['xh'],r['xa']]).all() for r in rows)))),'last':str(max(days).date())}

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
    return rows,schedule,errors

def refresh_training(years=10):
    rows,schedules,errors=collect(years); old={}
    path=DATA/'models.joblib'
    if path.exists(): old=joblib.load(path).get('models',{})
    models={}
    for l,rr in rows.items():
        print(f'{l}: {len(rr)} Spiele',flush=True)
        try:
            # Never replace a complete archive by a much smaller partial fetch.
            if l in old and (len(rr)<old[l]['n'] or (rr and str(max(r['date'] for r in rr).date())<old[l]['last'])): raise ValueError('unvollständiger Datenabruf')
            m=train(rr)
            if m: models[l]=m
        except Exception as e: errors.append(f'{l}: Training {type(e).__name__}')
    for l,m in old.items(): models.setdefault(l,m)
    obj={'models':models,'schedule':schedules,'errors':errors,'trained':now().isoformat()}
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
    for r in fixtures:
        m=obj.get('models',{}).get(r['league']); p=r['market']; source='Marktreferenz (Rückfall)' if p is not None else 'Keine ausreichenden Daten'
        if m:
            state=m['state']; known=all(state.get(r[k])['games']>=5 for k in ('home','away'))
            mode=m['regimes'].get(str(p is not None)) if known else None
            if mode:
                x=state.features(r['home'],r['away'],t.normalize(),p)[None,:]
                if p is None: x=x[:,:-3]
                q=prob(predict_model(mode['model'],mode['name'],x)[0])
                if q is not None: p=q; source='Automatische Auswahl: '+mode['name']
        rows.append(dict(league=r['league'],home=r['home'],away=r['away'],kickoff=r['kickoff'].isoformat(),round=r['round'],official=r['official'],current=r['current'],p=p.tolist() if p is not None else None,source=source))
    report={l:{'n':m['n'],'xg_n':m['xg_n'],'last':m['last'],'regimes':{k:{kk:vv for kk,vv in v.items() if kk!='model'} for k,v in m['regimes'].items()}} for l,m in obj.get('models',{}).items()}
    return {'updated':t.isoformat(),'trained':obj.get('trained'),'rows':rows,'report':report,'errors':errors,'market_stale':stale}

def publish(obj):
    dest=ROOT/'site'/'data.json'; dest.parent.mkdir(exist_ok=True); tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(forecast(obj),ensure_ascii=False,allow_nan=False),encoding='utf-8'); tmp.replace(dest)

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
