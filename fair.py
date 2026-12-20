"""FairOdds 7.0: chronological feature generation, model selection, live forecasts."""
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
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import log_loss

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; DATA.mkdir(exist_ok=True)
LEAGUES={'Bundesliga':'D1','2. Bundesliga':'D2','3. Liga':None,'DFB-Pokal':None,'Premier League':'E0','Serie A':'I1','La Liga':'SP1','Ligue 1':'F1','Champions League':None,'Europa League':None,'Conference League':None}
CONTEXT_LEAGUES={
    'Segunda División':('SP2','ES'), 'Championship':('E1','GB-ENG'),
    'Serie B':('I2','IT'), 'Ligue 2':('F2','FR'),
    'Eredivisie':('N1','NL'), 'First Division A':('B1','BE'),
    'Primeira Liga':('P1','PT'), 'Scottish Premiership':('SC0','GB-SCT'),
    'Süper Lig':('T1','TR'), 'Super League Greece':('G1','GR'),
}
# Additional domestic results from the existing xGMind archive, selected by
# exact provider competition code AND country (not by a possibly ambiguous label).
XG_CONTEXT={
    'QXC-LG-44b81aab':('Norway Eliteserien','Norway','NO'),
    'QXC-LG-92f06b91':('Czech Liga','Czech-Republic','CZ'),
    'QXC-LG-70b8f222':('Ekstraklasa','Poland','PL'),
    'QXC-LG-5f8bf161':('Austria Bundesliga','Austria','AT'),
    'QXC-LG-62a9268e':('Denmark Superliga','Denmark','DK'),
    'QXC-LG-a3ed421a':('Swiss Super League','Switzerland','CH'),
    'QXC-LG-279efd79':('Allsvenskan','Sweden','SE'),
    'QXC-LG-0915e6ea':('Romania Liga I','Romania','RO'),
    'QXC-LG-9eef2fe0':('Cyprus First Division','Cyprus','CY'),
    'QXC-LG-9910afae':('Israel Premier League','Israel','IL'),
    'QXC-LG-3ff531ca':('Croatia HNL','Croatia','HR'),
    'QXC-LG-b11559f6':('Ukraine Premier League','Ukraine','UA'),
}
GER={'Bundesliga':'bl1','2. Bundesliga':'bl2','3. Liga':'bl3'}
ALIASES={'Germany Bundesliga':'Bundesliga','German Bundesliga':'Bundesliga','Germany 2. Bundesliga':'2. Bundesliga','Germany Bundesliga 2':'2. Bundesliga','Bundesliga 2':'2. Bundesliga','Germany 2nd Bundesliga':'2. Bundesliga','Germany 3. Liga':'3. Liga','German 3. Liga':'3. Liga','Germany DFB Pokal':'DFB-Pokal','DFB Pokal':'DFB-Pokal','England Premier League':'Premier League','English Premier League':'Premier League','Italy Serie A':'Serie A','Italian Serie A':'Serie A','Spain La Liga':'La Liga','Spanish La Liga':'La Liga','France Ligue 1':'Ligue 1','French Ligue 1':'Ligue 1','UEFA Champions League':'Champions League','UEFA Europa League':'Europa League','UEFA Conference League':'Conference League','UEFA Europa Conference League':'Conference League','Europa Conference League':'Conference League'}
def norm(s): return re.sub(r'[^a-z0-9]+',' ',unicodedata.normalize('NFKD',str(s).lower().replace('ß','ss')).encode('ascii','ignore').decode()).strip()
ALIASES.update({'Ligue 1 France':'Ligue 1',"Ligue 1 McDonald's":'Ligue 1',"France Ligue 1 McDonald's":'Ligue 1'})
LLOOK={norm(k):v for k,v in {**{k:k for k in LEAGUES},**ALIASES}.items()}
# Explicit aliases only: ambiguous names must not be joined by fuzzy matching.
TEAM_GROUPS=['bayern munich|bayern munchen|fc bayern munchen|bayern','borussia dortmund|dortmund|bvb','tsg hoffenheim|hoffenheim|tsg 1899 hoffenheim','rb leipzig|leipzig|rasenballsport leipzig','borussia monchengladbach|m gladbach|gladbach|monchengladbach','bayer leverkusen|leverkusen|bayer 04 leverkusen','eintracht frankfurt|frankfurt|ein frankfurt','vfb stuttgart|stuttgart','werder bremen|bremen|sv werder bremen','vfl wolfsburg|wolfsburg','sc freiburg|freiburg','mainz|mainz 05|fsv mainz 05|1 fsv mainz 05','augsburg|fc augsburg','union berlin|1 fc union berlin','koln|cologne|fc koln|1 fc koln','hamburg|hamburger sv|hamburg sv|hsv','st pauli|fc st pauli','bochum|vfl bochum','dusseldorf|fortuna dusseldorf','hertha|hertha berlin|hertha bsc','schalke|schalke 04|fc schalke 04','hannover|hannover 96','paderborn|sc paderborn|sc paderborn 07','karlsruhe|karlsruher sc','nurnberg|nuremberg|1 fc nurnberg','bielefeld|arminia bielefeld|dsc arminia bielefeld','braunschweig|eintracht braunschweig','magdeburg|1 fc magdeburg','darmstadt|darmstadt 98|sv darmstadt 98','kiel|holstein kiel','furth|greuther furth|spvgg greuther furth','kaiserslautern|1 fc kaiserslautern','elversberg|sv elversberg|sv 07 elversberg|sv elversberg 07','preussen munster|munster|sc preussen munster|preuen munster|sc preuen munster','dresden|dynamo dresden|sg dynamo dresden','man united|manchester united|man utd','man city|manchester city','newcastle|newcastle united','wolves|wolverhampton|wolverhampton wanderers','tottenham|tottenham hotspur|spurs','brighton|brighton and hove albion|brighton hove albion','west ham|west ham united','nottingham forest|nott m forest|nottm forest','leeds|leeds united','sunderland|sunderland afc','bournemouth|afc bournemouth','paris sg|psg|paris saint germain','inter|inter milan|internazionale','milan|ac milan','roma|as roma','verona|hellas verona','real madrid|real madrid cf','ath madrid|atletico madrid|atletico de madrid','ath bilbao|athletic bilbao|athletic club','betis|real betis','sociedad|real sociedad','celta|celta vigo|rc celta','barcelona|fc barcelona','espanyol|rcd espanyol']
TEAM_GROUPS += ['heidenheim|1 fc heidenheim|1 fc heidenheim 1846|fc heidenheim','osnabruck|vfl osnabruck','cottbus|energie cottbus|fc energie cottbus','saarbrucken|1 fc saarbrucken|fc saarbrucken','aachen|alemannia aachen','ingolstadt|fc ingolstadt|fc ingolstadt 04','rostock|hansa rostock|fc hansa rostock','regensburg|jahn regensburg|ssv jahn regensburg','duisburg|msv duisburg','mannheim|waldhof mannheim|sv waldhof mannheim','wehen|wehen wiesbaden|sv wehen wiesbaden','essen|rot weiss essen|rotweiss essen','verl|sc verl','havelse|tsv havelse','meppen|sv meppen','wurzburger kickers|fc wurzburger kickers','sonnenhof grossaspach|sg sonnenhof grossaspach|sonnenhof groaspach|sg sonnenhof groaspach','viktoria koln|fc viktoria koln','fortuna koln|sc fortuna koln','hoffenheim ii|tsg hoffenheim ii|tsg 1899 hoffenheim ii','stuttgart ii|vfb stuttgart ii','red star belgrade|fk crvena zvezda|crvena zvezda','copenhagen|fc copenhagen|fc kopenhagen|fc kobenhavn','braga|sc braga|sporting braga','hearts|heart of midlothian','midtjylland|fc midtjylland','nordsjaelland|fc nordsjaelland','lugano|fc lugano','gent|kaa gent','alaves|deportivo alaves','ipswich|ipswich town','coventry|coventry city','hull|hull city','malaga|malaga cf','racing santander|real racing club','deportivo la coruna|rc deportivo la coruna|deportivo de la coruna','twente|fc twente','monaco|as monaco','napoli|ssc napoli','juventus|juventus turin','fiorentina|acf fiorentina']
TEAM_GROUPS += ['bayern munich ii|fc bayern munchen ii|bayern munchen ii','borussia dortmund ii|dortmund ii|bvb ii','sc freiburg ii|freiburg ii','hannover ii|hannover 96 ii','1860 munich|1860 munchen|tsv 1860 munchen','unterhaching|spvgg unterhaching','viktoria berlin|fc viktoria 1889 berlin','hallescher fc','zwickau|fsv zwickau','chemnitzer fc|chemnitz','kickers offenbach|offenbacher kickers','kickers emden|bsv kickers emden']
TEAM_GROUPS += ['crystal palace|crystal palace fc','arsenal|arsenal fc','chelsea|chelsea fc','liverpool|liverpool fc','everton|everton fc','fulham|fulham fc','brentford|brentford fc','aston villa|aston villa fc','burnley|burnley fc','leicester|leicester city','southampton|southampton fc','real valladolid|valladolid','rayo vallecano|rayo vallecano de madrid','real zaragoza|zaragoza','osasuna|ca osasuna','getafe|getafe cf','elche|elche cf','levante|levante ud','villarreal|villarreal cf','sevilla|sevilla fc','valencia|valencia cf','las palmas|ud las palmas','leganes|cd leganes','mallorca|rcd mallorca','girona|girona fc','cagliari|cagliari calcio','bologna|bologna fc','atalanta|atalanta bc','genoa|genoa cfc','torino|torino fc','udinese|udinese calcio','lazio|ss lazio','lecce|us lecce','parma|parma calcio','sassuolo|us sassuolo','venezia|venezia fc','monza|ac monza','como|como 1907','frosinone|frosinone calcio','marseille|olympique marseille','lyon|olympique lyonnais','lille|losc lille','nice|ogc nice','rennes|stade rennais','lens|rc lens','nantes|fc nantes','toulouse|toulouse fc','strasbourg|rc strasbourg','brest|stade brestois','reims|stade de reims','le havre|le havre ac','angers|angers sco','auxerre|aj auxerre','lorient|fc lorient','metz|fc metz','st etienne|as saint etienne|saint etienne','montpellier|montpellier hsc','bordeaux|girondins de bordeaux']
TEAM_GROUPS += ['nurnberg|nuremberg|1 fc nurnberg|fc nurnberg','kaiserslautern|1 fc kaiserslautern|fc kaiserslautern','magdeburg|1 fc magdeburg|fc magdeburg','carl zeiss jena|fc carl zeiss jena','lens|rc lens|racing club de lens','brest|stade brestois|stade brestois 29','marseille|olympique marseille|olympique de marseille','rennes|stade rennais|stade rennais fc|stade rennais fc 1901','monaco|as monaco|as monaco fc','lille|losc lille|lille osc','strasbourg|rc strasbourg|rc strasbourg alsace','paris sg|psg|paris saint germain|paris saint germain fc','troyes|es troyes ac|estac troyes','le mans|le mans fc','paris fc|paris football club']
# Exact spellings observed in the deployed club registry and common CSV names.
# No fuzzy matching, no generic reserve/women aliases.
TEAM_GROUPS += [
 'deportivo la coruna|deportivo a coruna|deportivo de a coruna|la coruna|rc deportivo|rc deportivo la coruna|rc deportivo de la coruna|deportivo de la coruna|rc deportivo a coruna',
 'real madrid|real madrid cf',
 'man united|manchester united fc|manchester united|man utd',
 'arsenal|fc arsenal|arsenal fc','liverpool|fc liverpool|liverpool fc',
 'milan|ac mailand|ac milan','inter|inter mailand|inter milan|internazionale',
 'roma|as rom|as roma','paris sg|paris st germain|paris saint germain|psg|paris saint germain fc',
 'lyon|olympique lyon|olympique lyonnais','lille|osc lille|losc lille|lille osc',
 'rennes|stade rennes|stade rennais|stade rennais fc|stade rennais fc 1901',
 'benfica|benfica lissabon|sl benfica','porto|fc porto',
 'sporting cp|sporting lisbon|sporting lissabon|sporting clube de portugal',
 'celtic|celtic glasgow|celtic fc','feyenoord|feyenoord rotterdam',
 'psv|psv eindhoven','az alkmaar|az','nec nijmegen|nec',
 'club brugge|fc brugge|club brugge kv','anderlecht|rsc anderlecht',
 'union saint gilloise|union st gilloise|union sg|royale union saint gilloise',
 'fenerbahce|fenerbahce sk','galatasaray|galatasaray istanbul',
 'besiktas|besiktas istanbul|besiktas jk','aek athens|aek athen',
 'olympiakos|olympiakos piraus|olympiakos piraeus|olympiacos|olympiacos piraeus|olympiacos fc',
 'olympiakos nicosia|olympiacos nicosia|olympiakos nikosia|olympiakos lefkosias',
 'sabah|sabah fk|sabah futbol klubu|sabah baku',
 'tsg hoffenheim|hoffenheim|tsg 1899 hoffenheim|1899 hoffenheim',
 'ofi crete|ofi kreta','shakhtar donetsk|schachtar donezk',
 'bodo glimt|fk bodo glimt|bod glimt|fk bod glimt','slavia prague|slavia prag|slavia praha|sk slavia praha',
 'sparta prague|sparta prag|ac sparta praha','viktoria plzen|viktoria pilsen|fc viktoria plzen',
 'sturm graz|sk puntigamer sturm graz|sk sturm graz',
 'red bull salzburg|fc red bull salzburg|rb salzburg',
 'ferencvaros|ferencvaros budapest|ferencvarosi tc',
 'lech poznan|kks lech poznan','jagiellonia bialystok|jagiellonia biaystok',
 'omonia nicosia|omonia nikosia','torreense|sc uniao torreense|scu torreense','hapoel beer sheva|hapoel beer scheva|hapoel be er sheva',
]
TEAM={norm(a):norm(group.split('|')[0]) for group in TEAM_GROUPS for a in group.split('|')}
def team(s): return TEAM.get(norm(s),norm(s))

UEFA_LEAGUE_PHASE={'Champions League':8,'Europa League':8,'Conference League':6}

def contextual_team(name,league=None,country=None):
    if not isinstance(name,str): return name
    n=norm(name); c=norm(country)
    # A bare name in a Cypriot domestic record is not the Greek club.
    if (league=='Cyprus First Division' or c=='cyprus') and n in {'olympiakos','olympiacos','olympiakos fc','olympiacos fc'}:
        return 'Olympiakos Nicosia'
    # Sabah FC is used in both Azerbaijan and Malaysia; use country/competition context.
    if c=='malaysia' and n in {'sabah','sabah fc','sabah fa'}: return 'Sabah FA'
    if (league in UEFA_LEAGUE_PHASE or c=='azerbaijan') and n in {'sabah','sabah fc','sabah fk','sabah futbol klubu'}:
        return 'Sabah FK'
    return name

CLUB_OBS=defaultdict(set)
CLUB_ID_NAMES=defaultdict(set)
def club_id(name):
    import hashlib
    return 'club-'+hashlib.sha256(team(name).encode()).hexdigest()[:20]
def observe_club(source,name,ident=None):
    if not name: return
    k=team(name); CLUB_OBS[k].add((source,str(name),str(ident) if ident is not None else ''))
    if ident is not None: CLUB_ID_NAMES[(source,str(ident))].add(k)
# Two exact club names with two historical OpenLigaDB IDs, observed in the 6.1 registry.
# These IDs are not merged globally or used as aliases for any other club.
OL_ID_VARIANTS={'borussia dortmund ii':{'187','1714'},'wurzburger kickers':{'398','4437'}}
def same_name_ids_ok(source,name,ids):
    return source=='OpenLigaDB' and set(ids)<=OL_ID_VARIANTS.get(name,set())

def source_conflicts(reg):
    blocked=defaultdict(set)
    for c in reg.get('conflicts',[]):
        if c['source']!='Wettbewerbsabgleich': blocked[c['source']].update(team(n) for n in c['names'])
    return blocked

def row_conflicted(r,blocked):
    names={team(r['home']),team(r['away'])}
    return len(names)!=2 or bool(names & blocked.get(r.get('data_source',''),set()))

def club_registry():
    conflicts=[{'source':a,'id':b,'names':sorted(v)} for (a,b),v in CLUB_ID_NAMES.items() if len(v)>1]
    by_name=defaultdict(set)
    for (source,ident),names in CLUB_ID_NAMES.items():
        for name in names: by_name[(source,name)].add(ident)
    conflicts.extend({'source':a,'id':None,'names':[b]} for (a,b),v in by_name.items() if len(v)>1 and not same_name_ids_ok(a,b,v))
    return {'version':1,'clubs':{club_id(k):{'canonical':k,'observations':[{'source':a,'name':b,'id':(c or None) if a in ('OpenLigaDB','PitchAPI') or a.startswith('OpenLigaDB:') else None} for a,b,c in sorted(v)]} for k,v in sorted(CLUB_OBS.items())},'conflicts':[{'source':c['source'],'id':c['id'] if c['source'] in ('OpenLigaDB','PitchAPI') or c['source'].startswith('OpenLigaDB:') else None,'names':c['names']} for c in conflicts]}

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
        r=requests.get(url,timeout=(8,30),headers={'User-Agent':'FairOdds research/7.0'}); r.raise_for_status()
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
        observe_club('Football-Data',r['HomeTeam']); observe_club('Football-Data',r['AwayTeam'])
        market=odds_prob([num(r.get('PS'+k)) for k in 'HDA'])
        rows.append(dict(data_source='Football-Data',league=league,date=date.normalize(),home=r['HomeTeam'],away=r['AwayTeam'],hg=hg,ag=ag,market=market,hs=num(r.get('HS')),as_=num(r.get('AS')),hst=num(r.get('HST')),ast=num(r.get('AST')),xh=np.nan,xa=np.nan))
    return rows

def openliga(raw,league,source='OpenLigaDB'):
    out=[]; fixtures=[]
    for m in json.loads(raw):
        date=utc(m.get('matchDateTimeUTC')); h=(m.get('team1') or {}).get('teamName'); a=(m.get('team2') or {}).get('teamName'); rnd=(m.get('group') or {}).get('groupOrderID')
        if pd.isna(date) or not h or not a: continue
        h,a=contextual_team(h,league),contextual_team(a,league)
        observe_club(source,h,(m.get('team1') or {}).get('teamId')); observe_club(source,a,(m.get('team2') or {}).get('teamId'))
        fixtures.append(dict(data_source=source,league=league,kickoff=date,home=h,away=a,round=rnd,finished=m.get('matchIsFinished') is True,market=None))
        if m.get('matchIsFinished') is not True: continue
        final=[x for x in m.get('matchResults',[]) if x.get('resultTypeID')==2]
        if len(final)!=1: continue
        hg,ag=num(final[0].get('pointsTeam1')),num(final[0].get('pointsTeam2'))
        if np.isfinite([hg,ag]).all() and min(hg,ag)>=0: out.append(dict(data_source=source,league=league,date=date.normalize(),home=h,away=a,hg=hg,ag=ag,market=None,hs=np.nan,as_=np.nan,hst=np.nan,ast=np.nan,xh=np.nan,xa=np.nan))
    return out,fixtures

def xg_index(raw):
    d=defaultdict(list)
    for r in read_csv(raw).to_dict('records'):
        date=utc(r.get('match_date')); x,y=num(r.get('xg_home')),num(r.get('xg_away'))
        if pd.isna(date) or not np.isfinite([x,y]).all() or min(x,y)<0 or max(x,y)>15: continue
        l=LLOOK.get(norm(r.get('league')))
        h=contextual_team(r.get('home_team'),l,r.get('country'))
        a=contextual_team(r.get('away_team'),l,r.get('country'))
        if not isinstance(h,str) or not isinstance(a,str) or team(h)==team(a): continue
        observe_club('xGMind',h); observe_club('xGMind',a)
        key=(date.normalize(),team(h),team(a))
        d[key].append((num(r.get('home_score')),num(r.get('away_score')),x,y))
    return d

def xg_context_rows(raw):
    # Only ordinary top-flight league results, never cups or extra-time scores.
    out=defaultdict(list); seen=set()
    for r in read_csv(raw).to_dict('records'):
        spec=XG_CONTEXT.get(r.get('league_code'))
        if not spec or norm(r.get('country'))!=norm(spec[1]): continue
        l=spec[0]; d=utc(r.get('match_date'))
        h,a=contextual_team(r.get('home_team'),l,spec[1]),contextual_team(r.get('away_team'),l,spec[1])
        gh,ga=num(r.get('home_score')),num(r.get('away_score'))
        if pd.isna(d) or d>=now().normalize() or not isinstance(h,str) or not isinstance(a,str) or team(h)==team(a) or not np.isfinite([gh,ga]).all() or min(gh,ga)<0 or not gh.is_integer() or not ga.is_integer(): continue
        k=(l,d.normalize(),team(h),team(a))
        if k in seen: continue
        seen.add(k); observe_club('xGMind',h); observe_club('xGMind',a)
        out[l].append(dict(data_source='xGMind',league=l,date=d.normalize(),home=h,away=a,hg=gh,ag=ga,market=None,hs=num(r.get('shots_total_home')),as_=num(r.get('shots_total_away')),hst=num(r.get('shots_on_target_home')),ast=num(r.get('shots_on_target_away')),xh=np.nan,xa=np.nan))
    return out

def merge_xg(rows,ix):
    for r in rows:
        matches=[(x,y) for hg,ag,x,y in ix.get((r['date'],team(r['home']),team(r['away'])),[]) if hg==r['hg'] and ag==r['ag']]
        if matches and len(set(matches))==1: r['xh'],r['xa']=matches[0]

class State:
    def __init__(self,shared=False): self.t={}; self.pending=[]; self.total=0; self.gh=0.; self.ga=0.; self.shared=shared
    def get(self,name):
        k=club_id(name)
        if k not in self.t: self.t[k]={'elo':1500.,'last':None,'games':0,'history':deque(maxlen=20),'xg':deque(maxlen=20),'competitions':deque(maxlen=20),'opponents':deque(maxlen=20),'venues':deque(maxlen=20)}
        return self.t[k]
    def release(self,date):
        # Respect archive publication lag in historical and live prediction.
        remaining=[]
        for available,h,a,x,y in self.pending:
            if available<=date:
                self.get(h)['xg'].append((x,y)); self.get(a)['xg'].append((y,x))
            else: remaining.append((available,h,a,x,y))
        self.pending=remaining
    def features(self,h,a,date,market,league=None):
        self.release(date)
        def describe(t):
            g=t['history']; x=t['xg']; rest=min(60,(date-t['last']).days) if t['last'] is not None else np.nan
            def mean(arr,i):
                v=[r[i] for r in arr if np.isfinite(r[i])]; return float(np.mean(v)) if v else np.nan
            g5=list(g)[-5:]; g20=list(g)
            return [t['elo'],t['games'],rest,*[mean(g5,i) for i in range(5)],*[mean(g20,i) for i in range(5)],mean(x,0),mean(x,1),len(x)]
        h1,a1=describe(self.get(h)),describe(self.get(a))
        base=[self.gh/max(1,self.total),self.ga/max(1,self.total)]
        extra=[]
        if self.shared:
            for name in (h,a):
                st=self.get(name); cs=list(st['competitions']); op=list(st['opponents']); ve=list(st['venues']); hist=list(st['history'])
                extra.extend([sum(c==l for c in cs)/max(1,len(cs)) for l in LEAGUES])
                extra.extend([float(np.mean(op)) if op else np.nan, sum(c==league for c in cs), *[float(np.mean([v[0]-v[1] for v,side in zip(hist,ve) if side==x])) if x in ve else np.nan for x in (0,1)]])
            extra.extend([int(league==l) for l in LEAGUES])
        return np.array([*h1,*a1,h1[0]-a1[0],*base,*extra,* (market if market is not None else [np.nan]*3)],float)
    def update(self,r):
        h,a=self.get(r['home']),self.get(r['away']); g1,g2=r['hg'],r['ag']; score=1 if g1>g2 else .5 if g1==g2 else 0
        if self.shared:
            for st,opp,venue in ((h,a,0),(a,h,1)):
                st['competitions'].append(r['league']); st['opponents'].append(opp['elo']); st['venues'].append(venue)
        expected=1/(1+10**(-(h['elo']-a['elo']+65)/400)); delta=20*(score-expected)
        h['elo']+=delta; a['elo']-=delta
        for t,g,j,s,sh,st in [(h,g1,g2,score,r['hs'],r['hst']),(a,g2,g1,1-score,r['as_'],r['ast'])]:
            t['history'].append((g,j,s,sh,st)); t['games']+=1; t['last']=r['date']
        if np.isfinite([r['xh'],r['xa']]).all(): self.pending.append((r['date']+pd.Timedelta(days=31),r['home'],r['away'],r['xh'],r['xa']))
        self.total+=1; self.gh+=g1; self.ga+=g2

def feature_set(rows,shared=False):
    state=State(shared); X=[]; y=[]; dates=[]
    # All matches on a day are predicted before any result of that day is consumed.
    for day,group in __import__('itertools').groupby(sorted(rows,key=lambda x:x['date']),key=lambda r:r['date']):
        group=list(group)
        for r in group:
            X.append(state.features(r['home'],r['away'],day,r['market'],r['league'])); y.append(0 if r['hg']>r['ag'] else 1 if r['hg']==r['ag'] else 2); dates.append(day)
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

# FairOdds 7: finite, predeclared recipes; market is a benchmark, not a feature
# that an unconstrained classifier may overwrite.
SELECTION_GAIN=.005
FOLD_TOLERANCE=.003
MARKET_WEIGHTS=(.15,.30,.50,.65)
BASE_RECIPES=('Prior','Elo','Poisson','Dixon-Coles','Logit:0.03','Logit:0.1','Boost:7','Boost:15','Forest:6','Forest:12','Ensemble:0.50')

def normalize_matrix(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all(): raise ValueError('Ungültige Wahrscheinlichkeiten')
    p=np.clip(p,1e-8,1.)
    return p/p.sum(axis=1,keepdims=True)

def temperature(p,T):
    return normalize_matrix(np.exp(np.log(normalize_matrix(p))/T))

def low_history_weight(X):
    # First 16 columns per club; count indices 1 and 17. Reduce overconfidence
    # with a fixed, declared ceiling when the evidence is limited.
    games=np.minimum(X[:,1],X[:,17])
    return np.clip(games/(games+12.),0,1)

def metrics(y,p):
    y=np.asarray(y,dtype=int); p=normalize_matrix(p)
    one=np.eye(3)[y]
    # Classwise equal-width calibration error (descriptive, sample-size dependent).
    total=0.
    for i in range(3):
        bins=np.minimum(9,np.floor(p[:,i]*10).astype(int))
        for b in range(10):
            mask=bins==b
            if mask.any(): total+=mask.mean()*abs(p[mask,i].mean()-one[mask,i].mean())/3
    return {'logloss':float(log_loss(y,p,labels=[0,1,2])),'brier':float(np.mean(np.sum((p-one)**2,axis=1))),'rps':float(np.mean(np.sum((np.cumsum(p,axis=1)[:,:2]-np.cumsum(one,axis=1)[:,:2])**2,axis=1)/2)),'ece':float(total),'n':int(len(y))}

class GoalModel:
    """Independent goals, optional Dixon-Coles low-score correction."""
    def __init__(self,rho=0.): self.rho=rho
    def fit(self,X,goals):
        def estimator():
            return make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),PoissonRegressor(alpha=1.,max_iter=200))
        self.home=estimator().fit(X,np.asarray(goals)[:,0])
        self.away=estimator().fit(X,np.asarray(goals)[:,1])
        return self
    def predict_proba(self,X):
        h=np.clip(self.home.predict(X),.05,8.); a=np.clip(self.away.predict(X),.05,8.)
        pmf=lambda v: np.stack([np.exp(-v)*v**i/math.factorial(i) for i in range(25)],axis=1)
        p=pmf(h)[:,:,None]*pmf(a)[:,None,:]
        rho=np.clip(np.full(len(h),self.rho),np.maximum(-.99/h,-.99/a),np.minimum(.99,.99/(h*a)))
        p[:,0,0]*=1-h*a*rho; p[:,0,1]*=1+h*rho; p[:,1,0]*=1+a*rho; p[:,1,1]*=1-rho
        return normalize_matrix(np.stack([np.tril(p,-1).sum(axis=(1,2)),np.trace(p,axis1=1,axis2=2),np.triu(p,1).sum(axis=(1,2))],axis=1))

class BasePredictor:
    def __init__(self,name): self.name=name
    def fit(self,X,y,goals):
        self.prior=(np.bincount(y,minlength=3)+1.)/(len(y)+3.)
        if self.name=='Prior': self.model=None
        elif self.name in ('Poisson','Dixon-Coles'):
            self.model=GoalModel(0. if self.name=='Poisson' else -.08).fit(X,goals)
        elif self.name=='Elo':
            self.model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=400)).fit(X[:,[0,16,32]],y)
        else: self.model=factory(self.name).fit(X,y)
        return self
    def predict(self,X):
        if self.name=='Prior': return np.tile(self.prior,(len(X),1))
        if self.name=='Elo': return normalize_matrix(self.model.predict_proba(X[:,[0,16,32]]))
        return normalize_matrix(self.model.predict_proba(X))

def independent_probability(base,X,T=1.,p=None):
    if p is None: p=base.predict(X)
    q=temperature(p,T)
    # This uncertainty adjustment is included during every validation/test fold.
    # Limit shrinkage to 30%; all estimates still use observed outcomes only.
    strength=.70+.30*low_history_weight(X)
    return normalize_matrix(q*strength[:,None]+base.prior[None,:]*(1-strength[:,None]))

def recipe_parts(name):
    if name=='Marktreferenz': return None,1.,0.
    if name.startswith('Mix/'):
        _,weight,temp,base=name.split('/',3); return base,float(temp),float(weight)
    if name.startswith('Ind/'):
        _,temp,base=name.split('/',2); return base,float(temp),None
    raise ValueError('Unbekanntes Prognoserezept: '+name)

class ForecastRecipe:
    def __init__(self,name,base): self.name=name; self.base=base
    def predict_proba(self,X):
        _,T,w=recipe_parts(self.name)
        features=X[:,:-3] if w is not None else X
        independent=independent_probability(self.base,features,T)
        if w is None: return independent
        # A low-history club can never receive more model weight than the validated ceiling.
        effective=w*low_history_weight(features)
        return normalize_matrix(independent*effective[:,None]+normalize_matrix(X[:,-3:])*(1-effective[:,None]))

def predict_model(model,name,X):
    if name=='Marktreferenz': return normalize_matrix(X[:,-3:])
    return model.predict_proba(X)

def stable_improvement(candidate,reference,fold_scores,gain=SELECTION_GAIN):
    x=fold_scores.get(candidate,[]); y=fold_scores.get(reference,[])
    if len(x)<2 or len(x)!=len(y): return False
    # Same chronological validation matches; require improvement on a majority
    # of windows and no material degradation on any one of them.
    diffs=np.asarray(y)-np.asarray(x)
    return bool(np.mean(diffs)>=gain and np.sum(diffs>0)>len(diffs)/2 and np.min(diffs)>=-FOLD_TOLERANCE)

def select_recipe(scores,fold_scores,baseline,incumbent=None,market=False):
    if baseline not in scores: return None
    # A previous recipe is re-evaluated on the SAME validation windows, never
    # compared to a stale score from a different historical sample.
    active=baseline
    if incumbent in scores and incumbent!=baseline and stable_improvement(incumbent,baseline,fold_scores): active=incumbent
    for name in sorted(scores,key=lambda n:(scores[n],n)):
        if name==active: continue
        if not stable_improvement(name,active,fold_scores): continue
        if name!=baseline and not stable_improvement(name,baseline,fold_scores): continue
        active=name; break
    return active

def train(rows,target=None,prepared=None,incumbents=None):
    ordered=sorted(rows,key=lambda x:x['date'])
    X,y,days,state=prepared if prepared is not None else feature_set(ordered,shared=target is not None)
    if target is not None:
        keep=np.array([r['league']==target for r in ordered],bool)
        X,y,days=X[keep],y[keep],days[keep]
        ordered=[r for r,k in zip(ordered,keep) if k]
    if len(y)<(150 if target in CUPS else 300) or len(set(y))<3: return None
    goals=np.asarray([[r['hg'],r['ag']] for r in ordered],float)
    independent=X[:,:-3]
    distinct=np.unique(days)
    if len(distinct)<20: return None
    # Three forward validation windows, final 20% completely excluded from selection.
    cut=[distinct[int(len(distinct)*f)] for f in (.50,.60,.70,.80)]
    te=days>=cut[-1]; pre=~te; market_ok=np.isfinite(X[:,-3:]).all(axis=1)
    folds=[(days<lo,(days>=lo)&(days<hi)) for lo,hi in zip(cut[:-1],cut[1:])]
    if any(v.sum()<20 or len(set(y[u]))<3 for u,v in folds):
        # Sparse cup data: two longer windows, not a single lucky split.
        cut=[distinct[int(len(distinct)*f)] for f in (.50,.65,.80)]
        folds=[(days<lo,(days>=lo)&(days<hi)) for lo,hi in zip(cut[:-1],cut[1:])]
    if any(v.sum()<15 or len(set(y[u]))<3 for u,v in folds): return None
    names=[f'Ind/{T}/{base}' for base in BASE_RECIPES for T in (1.,1.2)]
    mixes=[f'Mix/{w}/{T}/{base}' for base in BASE_RECIPES if base!='Prior' for T in (1.,1.2) for w in MARKET_WEIGHTS]
    candidates={'False':names,'True':['Marktreferenz']+mixes}
    predictions={k:defaultdict(list) for k in candidates}
    n_fold={k:[] for k in candidates}
    # Market samples must be sufficient in EVERY validation window and in holdout.
    market_enabled=bool((te&market_ok).sum()>=25 and all((v&market_ok).sum()>=20 for u,v in folds))
    for u,v in folds:
        V=independent[v]; yy=y[v]; market_v=market_ok[v]
        n_fold['False'].append(int(v.sum()))
        if market_enabled:
            n_fold['True'].append(int(market_v.sum()))
            predictions['True']['Marktreferenz'].append(float(log_loss(yy[market_v],X[v][market_v,-3:],labels=[0,1,2])))
        for base_name in BASE_RECIPES:
            try:
                base=BasePredictor(base_name).fit(independent[u],y[u],goals[u])
                raw_prediction=base.predict(V)
                for T in (1.,1.2):
                    q=independent_probability(base,V,T,p=raw_prediction)
                    predictions['False'][f'Ind/{T}/{base_name}'].append(float(log_loss(yy,q,labels=[0,1,2])))
                    if market_enabled and base_name!='Prior':
                        weight=low_history_weight(V[market_v])
                        for w in MARKET_WEIGHTS:
                            alpha=w*weight[:,None]
                            blend=normalize_matrix(q[market_v]*alpha+X[v][market_v,-3:]*(1-alpha))
                            predictions['True'][f'Mix/{w}/{T}/{base_name}'].append(float(log_loss(yy[market_v],blend,labels=[0,1,2])))
            except (ValueError,FloatingPointError,OverflowError,TypeError):
                continue
    regimes={}; incumbents=incumbents or {}
    for k in ('False','True'):
        if k=='True' and not market_enabled: continue
        fs={n:[float(z) for z in v] for n,v in predictions[k].items() if len(v)==len(folds)}
        scores={n:float(np.average(v,weights=n_fold[k])) for n,v in fs.items()}
        baseline='Marktreferenz' if k=='True' else 'Ind/1.0/Prior'
        best=select_recipe(scores,fs,baseline,incumbents.get(k),k=='True')
        if best is None: continue
        mask=te&(market_ok if k=='True' else np.ones(len(y),bool))
        if not mask.any(): continue
        base,T,w=recipe_parts(best)
        def fit_recipe(sub):
            return None if base is None else ForecastRecipe(best,BasePredictor(base).fit(independent[sub],y[sub],goals[sub]))
        # The test set is for reporting only. Neither candidate, scope, nor weight
        # is selected on its score; after reporting the chosen recipe is refitted.
        frozen=fit_recipe(pre)
        test=metrics(y[mask],predict_model(frozen,best,X[mask] if k=='True' else independent[mask]))
        baseline_test=metrics(y[mask],X[mask,-3:]) if k=='True' else None
        live=fit_recipe(np.ones(len(y),bool))
        regimes[k]={'name':best,'model':live,'test':test,'market_test':baseline_test,'validation':scores,
                    'fold_scores':fs,'selected_validation':scores[best],'train_n':len(y),
                    'market_train_n':int(market_ok.sum()),'test_from':str(distinct[int(len(distinct)*.80)].date()),
                    'validation_folds':len(folds),'selection_baseline':baseline,'incumbent':incumbents.get(k),
                    'model_weight_ceiling':w if w is not None else None,'temperature':T,
                    'decision':'Markt bleibt Referenz' if best=='Marktreferenz' else 'Mehrfenster-Prüfung bestanden' if best!=baseline else 'Konservative Basis'}
    return {'state':state,'regimes':regimes,'n':len(y),'xg_n':int(sum(np.isfinite([r['xh'],r['xa']]).all() for r in ordered)),'last':str(max(days).date())}


# FairOdds 6: optional providers. Secrets are read only in the server process.
# Only aggregate derived context is published. No credentials or raw player records are committed.
CUPS={'DFB-Pokal','Champions League','Europa League','Conference League'}
PITCH_COUNTRIES={'Bundesliga':'Germany','2. Bundesliga':'Germany','3. Liga':'Germany','DFB-Pokal':'Germany','Premier League':'England','Serie A':'Italy','La Liga':'Spain','Ligue 1':'France'}
APISPORT_IDS={'DFB-Pokal':81,'Champions League':2,'Europa League':3,'Conference League':848}
PITCH_NAMES={'2. Bundesliga':['2 bundesliga','bundesliga 2','2nd bundesliga'],'3. Liga':['3 liga','3rd liga'],'La Liga':['la liga','laliga','primera division'],'Ligue 1':['ligue 1','ligue 1 mcdonald s'],'DFB-Pokal':['dfb pokal','dfb cup','germany dfb pokal'],'Champions League':['champions league','uefa champions league'],'Europa League':['europa league','uefa europa league'],'Conference League':['conference league','uefa conference league','uefa europa conference league','europa conference league']}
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
            r=requests.get(self.base+path,params=params or {},headers={self.header:self.key,'User-Agent':'FairOdds research/7.0'},timeout=(5,15),allow_redirects=False)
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
        codes={'Germany':{'de','deu','ger','germany'},'England':{'gb eng','eng','en','england'},'Italy':{'it','ita','italy'},'Spain':{'es','esp','spain'},'France':{'fr','fra','france'}}
        cand=[]
        for q in leagues:
            if not isinstance(q,dict) or norm(q.get('name')) not in names: continue
            country=q.get('country'); country=country.get('name') or country.get('code') if isinstance(country,dict) else country
            vals={norm(x) for x in (country,q.get('country_code')) if x}
            if want and not (vals & codes[want]): continue
            if not want and vals and not (vals & {'europe','world','international','uefa','eu','int','eur','worldwide'}): continue
            if isinstance(q.get('id'),str) and re.fullmatch(r'l_[A-Za-z0-9]+',q['id']): cand.append(q['id'])
        if len(set(cand))==1: out[l]=cand[0]
    return out

def pitch_match(q,l):
    h=q.get('home_team') or {}; a=q.get('away_team') or {}; date=utc(q.get('time_utc')); mid=q.get('id')
    if not isinstance(mid,str) or not re.fullmatch(r'm_[A-Za-z0-9]+',mid) or pd.isna(date) or not h.get('name') or not a.get('name') or not h.get('id') or not a.get('id'): return None
    hn,an=contextual_team(h['name'],l),contextual_team(a['name'],l)
    observe_club('PitchAPI',hn,h['id']); observe_club('PitchAPI',an,a['id'])
    status=str(q.get('status','')).lower(); rnd=q.get('round_name',q.get('round')); rnd=rnd.get('name',rnd.get('number')) if isinstance(rnd,dict) else rnd
    if not isinstance(rnd,(str,int)): rnd=None
    # Cup total scores are not automatically 90-minute scores. Only explicit regulation scores qualify.
    if l in CUPS:
        # Do not infer the result from the documented final score, which may include extra time.
        gh,ga=np.nan,np.nan
    else: gh,ga=num(q.get('score_home')),num(q.get('score_away'))
    return dict(data_source='PitchAPI',league=l,id=mid,home=hn,away=an,hi=str(h['id']),ai=str(a['id']),kickoff=date,round=rnd,status=status,finished=status=='finished',market=None,hg=gh,ag=ga)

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
                    h,a=contextual_team(h,l),contextual_team(a,l)
                    observe_club('API-Football',h,(te.get('home') or {}).get('id')); observe_club('API-Football',a,(te.get('away') or {}).get('id'))
                    rows[l].append(dict(data_source='API-Football',league=l,date=date.normalize(),home=h,away=a,hg=gh,ag=ga,market=None,hs=np.nan,as_=np.nan,hst=np.nan,ast=np.nan,xh=np.nan,xa=np.nan))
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
    allm=[m for m in allm if not row_conflicted(m,source_conflicts(club_registry()))]
    # Exact canonical team/date/score match only, no fuzzy cross-competition joins.
    ix=defaultdict(list)
    blocked=source_conflicts(club_registry())
    for l,rr in rows.items():
        for r in rr:
            if not row_conflicted(r,blocked): ix[(l,r['date'].date(),team(r['home']),team(r['away']))].append(r)
    pool=[]
    for m in allm:
        if not m['finished'] or m['kickoff']>=now().normalize(): continue
        if m['league'] not in CUPS and not np.isfinite([m['hg'],m['ag']]).all(): continue
        k=(m['league'],m['kickoff'].date(),team(m['home']),team(m['away'])); match=ix.get(k,[])
        if not match:
            if not np.isfinite([m['hg'],m['ag']]).all(): continue
            if min(m['hg'],m['ag'])<0: continue
            if any(k2[0]==m['league'] and k2[1]==m['kickoff'].date() and {k2[2],k2[3]} & {k[2],k[3]} for k2 in ix): continue
            # Missing domestic market/shot statistics stay missing. Cup scores require explicit regulation fields.
            l=m['league']; r=dict(data_source='PitchAPI',league=l,date=m['kickoff'].normalize(),home=m['home'],away=m['away'],hg=m['hg'],ag=m['ag'],market=None,hs=np.nan,as_=np.nan,hst=np.nan,ast=np.nan,xh=np.nan,xa=np.nan); rows[l].append(r); ix[k]=[r]; match=[r]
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
        if ms:
            schedule[l]=[dict(data_source='PitchAPI',league=l,kickoff=m['kickoff'],home=m['home'],away=m['away'],round=m['round'],finished=m['finished'],market=None) for m in ms]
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
        blocked=source_conflicts(club_registry())
        ls=[m for m in ls if not row_conflicted(m,blocked)]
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
    hn,an=contextual_team(h['name'],l),contextual_team(a['name'],l)
    observe_club('SportsAPI Pro',hn,h.get('id')); observe_club('SportsAPI Pro',an,a.get('id'))
    hs=e.get('homeScore') or {}; aw=e.get('awayScore') or {}; gh=ga=np.nan
    if st=='finished' and isinstance(hs,dict) and isinstance(aw,dict):
        if l in CUPS:
            # Require explicit normal-time totals; no shootout or extra-time totals as labels.
            gh,ga=num(hs.get('normaltime')),num(aw.get('normaltime'))
        else: gh,ga=num(hs.get('normaltime',hs.get('current'))),num(aw.get('normaltime',aw.get('current')))
    return dict(data_source='SportsAPI Pro',league=l,id=ident,home=hn,away=an,kickoff=t,round=rnd,status=st,finished=st=='finished',market=None,hg=gh,ag=ga)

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
    blocked=source_conflicts(club_registry())
    for m in events:
        if row_conflicted(m,blocked): continue
        l=m['league']
        if m['finished'] and m['kickoff']<t.normalize() and np.isfinite([m['hg'],m['ag']]).all() and min(m['hg'],m['ag'])>=0:
            k=(m['kickoff'].date(),team(m['home']),team(m['away']))
            existing=[r for r in rows[l] if not row_conflicted(r,blocked) and (r['date'].date(),team(r['home']),team(r['away']))==k]
            if not existing and l in CUPS:
                rows[l].append(dict(data_source='SportsAPI Pro',league=l,date=m['kickoff'].normalize(),home=m['home'],away=m['away'],hg=m['hg'],ag=m['ag'],market=None,hs=np.nan,as_=np.nan,hst=np.nan,ast=np.nan,xh=np.nan,xa=np.nan))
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


UEFA_SABAH_SOURCE='https://www.uefa.com/uefachampionsleague/news/02a8-2176fa83582b-d99f0b27f405-1000--champions-league-league-phase-fixtures-and-results-by-team/'
# Six factual 90-minute results checked against UEFA on 2026-12-20.
# Never a hardcoded prediction; only fallback historical observations for a known source gap.
UEFA_VERIFIED_RESULTS=[
    ('2026-09-10','Manchester United','Sabah FK',4,0),
    ('2026-10-13','Sabah FK','Slavia Praha',2,0),
    ('2026-10-20','Sabah FK','Borussia Dortmund',1,2),
    ('2026-11-04','Viking','Sabah FK',4,1),
    ('2026-11-25','Sabah FK','Barcelona',1,4),
    ('2026-12-08','Villarreal','Sabah FK',4,2),
]

def league_phase_results(raw,l,year,source,t):
    if l not in UEFA_LEAGUE_PHASE or year<2024: return []
    results,fixtures=openliga(raw,l,source=source)
    lower=pd.Timestamp(f'{year}-09-01',tz='UTC')
    upper=pd.Timestamp(f'{year+1}-02-01',tz='UTC')
    groups=defaultdict(list)
    for r in fixtures:
        phase=cup_round_key(r.get('round'))
        if isinstance(phase,int) and 1<=phase<=UEFA_LEAGUE_PHASE[l] and lower<=r['kickoff']<upper and named_cup_fixture(r):
            groups[phase].append(r)
    allowed=set()
    for games in groups.values():
        # League phase = exactly eighteen distinct games, thirty-six distinct clubs
        # on one matchday window. Reject knockout rounds, incomplete or duplicate fixtures.
        names=[team(r[k]) for r in games for k in ('home','away')]
        if len(games)!=18 or len(set(names))!=36: continue
        if max(r['kickoff'] for r in games)-min(r['kickoff'] for r in games)>pd.Timedelta(days=4): continue
        allowed.update((r['kickoff'].normalize(),team(r['home']),team(r['away'])) for r in games if r['finished'] and r['kickoff']<t.normalize())
    return [r for r in results if (r['date'],team(r['home']),team(r['away'])) in allowed]

def merge_league_phase_results(rows,additions,errors,authoritative=False):
    for r in additions:
        l=r['league']; day=r['date']; pair=(team(r['home']),team(r['away']))
        if pair[0]==pair[1]: continue
        # Exact identity plus date, and do not duplicate a club's match in the same competition/day.
        related=[x for x in rows[l] if x['date']==day and set(pair)&{team(x['home']),team(x['away'])}]
        identical=[x for x in related if (team(x['home']),team(x['away']))==pair and (x['hg'],x['ag'])==(r['hg'],r['ag'])]
        if len(related)==1 and identical: continue
        if related:
            if not authoritative:
                errors.append(l+': abweichendes Ergebnis beim Ligaphasenabgleich; nicht übernommen')
                continue
            # A UEFA-verified result supersedes only competing rows for this same matchday and club.
            related_ids={id(y) for y in related}; rows[l]=[x for x in rows[l] if id(x) not in related_ids]
        rows[l].append(r)

def add_uefa_history(rows,errors,t):
    year=season_year(t); catalog={}
    try:
        raw,_=fetch('https://api.openligadb.de/getavailableleagues',21600)
        catalog=ol_cup_catalog(raw,year)
    except Exception: errors.append('UEFA-Ergebniskatalog derzeit nicht verfügbar')
    if year==2026:
        for l,code in {'Champions League':'ucl','Europa League':'uel2026','Conference League':'uecl2026'}.items():
            codes=catalog.setdefault(l,[])
            if code not in codes: codes.insert(0,code)
    for l in UEFA_LEAGUE_PHASE:
        for code in catalog.get(l,[])[:3]:
            try:
                raw,_=fetch(f'https://api.openligadb.de/getmatchdata/{code}/{year}',1800)
                official=league_phase_results(raw,l,year,'OpenLigaDB: '+l+' ('+code+')',t)
                blocked=source_conflicts(club_registry())
                merge_league_phase_results(rows,[r for r in official if not row_conflicted(r,blocked)],errors)
            except Exception:
                errors.append(l+': Ligaphasenergebnisse '+code+' nicht verfügbar')
    verified=[]
    for day,h,a,hg,ag in UEFA_VERIFIED_RESULTS:
        dt=utc(day)
        if dt>=t.normalize(): continue
        observe_club('UEFA',h); observe_club('UEFA',a)
        verified.append(dict(data_source='UEFA',league='Champions League',date=dt,home=h,away=a,hg=hg,ag=ag,market=None,hs=np.nan,as_=np.nan,hst=np.nan,ast=np.nan,xh=np.nan,xa=np.nan))
    merge_league_phase_results(rows,verified,errors,authoritative=True)
    # Keep a visible, source-specific diagnostic when this fallback is available.
    if verified: print('UEFA: '+str(len(verified))+' verifizierte historische Sabah-Partien abgeglichen',flush=True)

# Separate licenses and source archives; restricted API responses never enter these
# files. Persistent files contain only normalized results with explicit provenance.
OPEN_ARCHIVES={
    'openliga':('openliga_results.json','ODbL-1.0','https://www.openligadb.de/','https://opendatacommons.org/licenses/odbl/1-0/'),
    'xgmind':('xgmind_results.json','CC-BY-4.0','https://github.com/ddzyx/xgmind-football-xg-dataset','https://creativecommons.org/licenses/by/4.0/'),
}
QUALITY_PATH=ROOT/'state'/'model_quality.json'
def read_json_safe(path,default):
    try: return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default
    except (ValueError,OSError): return default

def archive_source(r):
    source=r.get('data_source','')
    if source=='OpenLigaDB' or source.startswith('OpenLigaDB:'): return 'openliga'
    if source=='xGMind': return 'xgmind'
    return None

def result_identity(r):
    return archive_key(r['league'],r['date'].date(),r['home'],r['away'])

def serialize_result(r,kind):
    # No market, IDs or data from other providers. For OpenLigaDB strip the xG
    # and shots that may have been attached by a different data source.
    out={k:r[k] for k in ('league','home','away','hg','ag','data_source')}
    out['date']=r['date'].isoformat()
    for k in ('hs','as_','hst','ast','xh','xa'):
        v=num(r.get(k)); out[k]=float(v) if kind=='xgmind' and np.isfinite(v) else None
    return out

def restore_open_results(rows,errors,t,root=None,years=10):
    root=root or ROOT/'state'
    statistics={}
    min_day=pd.Timestamp(f'{season_year(t)-max(years,3)+1}-07-01',tz='UTC')
    key_index={result_identity(r) for rr in rows.values() for r in rr}
    occupied={(r['league'],r['date'],team(r[side])) for rr in rows.values() for r in rr for side in ('home','away')}
    for kind,(filename,license,source,license_url) in OPEN_ARCHIVES.items():
        path=root/filename; previous=read_json_safe(path,{})
        if not isinstance(previous,dict) or (path.exists() and previous.get('schema')!=1):
            errors.append(filename+': ungültiges Archiv; vorhandene Datei wird nicht überschrieben'); continue
        records={}
        restored=0; observed=0
        for stored in previous.get('results',[]):
            if not isinstance(stored,dict) or archive_source(stored)!=kind: continue
            d=utc(stored.get('date')); h,a=stored.get('home'),stored.get('away')
            hg,ag=num(stored.get('hg')),num(stored.get('ag')); l=stored.get('league')
            if pd.isna(d) or d>=t.normalize() or not isinstance(h,str) or not isinstance(a,str) or team(h)==team(a) or not np.isfinite([hg,ag]).all() or min(hg,ag)<0 or not isinstance(l,str): continue
            rr={**stored,'date':d.normalize(),'hg':hg,'ag':ag,'market':None}
            for k in ('hs','as_','hst','ast','xh','xa'): rr[k]=num(stored.get(k))
            key=result_identity(rr); records[key]=serialize_result(rr,kind)
            slots={(l,rr['date'],team(h)),(l,rr['date'],team(a))}
            if rr['date']<min_day or key in key_index or slots&occupied: continue
            # Rehydrate only the exact, previously observed identities.
            observe_club(rr['data_source'],h); observe_club(rr['data_source'],a)
            rows[l].append(rr); key_index.add(key); occupied.update(slots); restored+=1
        for l,rr in rows.items():
            for r in rr:
                if archive_source(r)!=kind or r['date']>=t.normalize(): continue
                key=result_identity(r); records[key]=serialize_result(r,kind); observed+=1
        payload={'schema':1,'license':license,'attribution':source,'license_url':license_url,
                 'changes':'Normalisierte Spiel- und Ergebnisdaten; Fremdquellenfelder aus OpenLigaDB entfernt.',
                 'results':[records[k] for k in sorted(records)]}
        if payload!=previous: atomic_json(path,payload)
        statistics[kind]={'stored':len(records),'restored':restored,'observed':observed}
    return statistics

def tipsaudit_history(rows,errors,t):
    # Same-source pre-kickoff snapshot, no closing-line prices or retroactive picks.
    # Join only to a score-bearing result on exact date/clubs AND 1X2.
    url='https://raw.githubusercontent.com/tipsaudit/track-record-public/main/datasets/tipsaudit-predictions-all.csv'
    matches=defaultdict(list)
    try:
        raw,stale=fetch(url,21600)
        for r in read_csv(raw).to_dict('records'):
            l=LLOOK.get(norm(r.get('league'))); d=utc(r.get('kickoff_utc'))
            h,a=r.get('home'),r.get('away')
            if not l or pd.isna(d) or d>=t.normalize() or not isinstance(h,str) or not isinstance(a,str): continue
            if str(r.get('void_reason','')).strip().lower() not in ('','nan','none'): continue
            if str(r.get('teams_reversed_after_logging','0')).strip() not in ('0','0.0','false','False'): continue
            y={'1':0,'X':1,'2':2}.get(str(r.get('result')).upper())
            q=prob([num(r.get('fair_prob_'+k)) for k in ('home','draw','away')])
            if y is None or q is None: continue
            h,a=contextual_team(h,l),contextual_team(a,l)
            matches[(l,d.normalize(),team(h),team(a))].append((y,q))
        if stale: errors.append('TipsAudit Historie: ältere Stichprobe')
    except Exception as e: errors.append('TipsAudit Historie: '+type(e).__name__)
    counts=defaultdict(int)
    for l,rr in rows.items():
        if l not in LEAGUES: continue
        for r in rr:
            key=(l,r['date'],team(r['home']),team(r['away']))
            y=0 if r['hg']>r['ag'] else 1 if r['hg']==r['ag'] else 2
            q=matches.get(key,[])
            if len(q)==1 and q[0][0]==y:
                r['market']=q[0][1]; counts[l]+=1
    return dict(counts)

def tipsaudit_settlements(t,errors):
    # One match/outcome per exact date and club mapping; no void/reversed guesses.
    out={}; ambiguous=set()
    try:
        raw,_=fetch('https://raw.githubusercontent.com/tipsaudit/track-record-public/main/data/latest.json',21600)
        obj=json.loads(raw)
        for r in obj.get('predictions',[]):
            l=LLOOK.get(norm(r.get('league'))); d=utc(r.get('kickoff_utc')); h,a=r.get('home'),r.get('away')
            if not l or pd.isna(d) or d+pd.Timedelta(hours=3)>t or not h or not a: continue
            if r.get('settled') not in (True,1) or r.get('void_reason') or r.get('teams_reversed_after_logging') not in (0,False): continue
            y={'1':0,'X':1,'2':2}.get(str(r.get('result')).upper())
            if y is None: continue
            h,a=contextual_team(h,l),contextual_team(a,l)
            k=archive_key(l,d.date(),h,a)
            if k in out and out[k]!=y: ambiguous.add(k)
            out[k]=y
    except Exception as e: errors.append('TipsAudit Ergebnisse: '+type(e).__name__)
    return {k:v for k,v in out.items() if k not in ambiguous}

def selected_scope(local,global_,incumbent_scope=None):
    if not local: return global_
    if not global_: return local
    # Compare selected recipes, not the best score of a rejected challenger.
    def compare(a,b):
        x=a.get('fold_scores',{}).get(a['name'],[]); y=b.get('fold_scores',{}).get(b['name'],[])
        return stable_improvement('a','b',{'a':x,'b':y})
    incumbent=global_ if incumbent_scope=='übergreifend' else local
    challenger=local if incumbent is global_ else global_
    return challenger if compare(challenger,incumbent) else incumbent

def coverage_reduced(count,last,prior):
    if not prior: return False
    return bool(count<prior.get('n',0)*.95 or (prior.get('last') and (not last or last<prior['last'])))


def collect(years=10):
    current=season_year(now()); jobs=[]; errors=[]; rows=defaultdict(list); schedule={}
    for league,code in LEAGUES.items():
        if code:
            for year in range(current-years+1,current+1):
                sc=f'{year%100:02}{(year+1)%100:02}'; jobs.append((league,'csv',year,f'https://www.football-data.co.uk/mmz4281/{sc}/{code}.csv'))
        if league in GER:
            for year in (range(current-years+1,current+1) if league=='3. Liga' else [current]): jobs.append((league,'ol',year,f'https://api.openligadb.de/getmatchdata/{GER[league]}/{year}'))
    # Three recent seasons of additional leagues make promoted and international
    # clubs available to the shared chronological state, not the public league selector.
    for league,(code,_) in CONTEXT_LEAGUES.items():
        for year in range(current-min(3,years)+1,current+1):
            sc=f'{year%100:02}{(year+1)%100:02}'
            jobs.append((league,'csv',year,f'https://www.football-data.co.uk/mmz4281/{sc}/{code}.csv'))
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
        for league,rr in xg_context_rows(raw).items(): rows[league].extend(rr)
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
    add_uefa_history(rows,errors,now())
    for l in UEFA_LEAGUE_PHASE: merge_xg(rows[l],ix)
    open_stats=restore_open_results(rows,errors,now(),years=years)
    for l,rr in rows.items(): merge_xg(rr,ix)
    pro_extra,_=pro_training(rows,errors)
    extra,pitch_schedule=pitch_training(rows,errors)
    extra.update(pro_extra)
    extra['open_archive']=open_stats
    blocked=source_conflicts(club_registry())
    for l,rr in rows.items():
        unique={}
        for r in rr:
            if row_conflicted(r,blocked): continue
            unique.setdefault((r['date'],team(r['home']),team(r['away'])),r)
        rows[l]=list(unique.values())
    extra['market_history']=tipsaudit_history(rows,errors,now())
    for l,fx in pitch_schedule.items():
        if l not in GER and fx: schedule[l]=fx
    return rows,schedule,errors,extra

def refresh_training(years=10):
    rows,schedules,errors,extra=collect(years); old={}
    path=DATA/'models.joblib'
    if path.exists():
        try:
            cached=joblib.load(path); old=cached.get('models',{}) if cached.get('schema')=='7.0' else {}
        except Exception as e: errors.append('Modellcache nicht lesbar; Neutraining: '+type(e).__name__)
    manifest=read_json_safe(QUALITY_PATH,{})
    if not isinstance(manifest,dict): manifest={}
    window_start=season_year(now())-years+1
    rolled=manifest.get('window_start',window_start)<window_start
    prior=manifest.get('leagues',{})
    models={}; quality={}
    current_registry=club_registry()
    registry=merge_registry(read_registry(),current_registry)
    registry['conflicts']=current_registry['conflicts']
    countries={'Bundesliga':'DE','2. Bundesliga':'DE','3. Liga':'DE','Premier League':'GB-ENG','Serie A':'IT','La Liga':'ES','Ligue 1':'FR'}
    countries.update({l:country for l,(_,country) in CONTEXT_LEAGUES.items()})
    countries.update({l:country for l,_,country in XG_CONTEXT.values()})
    memberships=defaultdict(set)
    for l,rr in rows.items():
        if l in countries:
            for r in rr:
                for name in (r['home'],r['away']): memberships[team(name)].add(countries[l])
    registry['conflicts'].extend({'source':'Wettbewerbsabgleich','id':None,'names':[n]} for n,cs in memberships.items() if len(cs)>1)
    ambiguous={team(n) for c in registry.get('conflicts',[]) if c['source']=='Wettbewerbsabgleich' for n in c['names']}
    blocked=source_conflicts(registry)
    def valid(r): return not row_conflicted(r,blocked) and not ({team(r['home']),team(r['away'])}&ambiguous)
    if registry['conflicts']: errors.append('Vereinsregister: Konflikte werden quellenbezogen geprüft; länderübergreifende Identitätskonflikte bleiben gesperrt')
    all_rows=sorted([r for rr in rows.values() for r in rr if valid(r)],key=lambda r:r['date'])
    global_loss=bool(manifest.get('global_count') and len(all_rows)<(.85 if rolled else .95)*manifest['global_count'])
    shared=feature_set(all_rows,shared=True)
    retained=[]
    for l in LEAGUES:
        rr=[r for r in rows.get(l,[]) if valid(r)]
        count=len(rr); last=str(max(r['date'] for r in rr).date()) if rr else None
        prev=prior.get(l,{}) or ({'n':old[l]['n'],'last':old[l]['last'],'regimes':{k:{'name':v['name'],'scope':v.get('scope')} for k,v in old[l]['regimes'].items()}} if l in old else {})
        print(f'{l}: {count} Spiele',flush=True)
        if coverage_reduced(count,last,{**prev,'n':prev.get('n',0)*(.85/.95 if rolled else 1.)}) or global_loss:
            if l in old:
                models[l]=old[l]; quality[l]=prev; retained.append(l)
                errors.append(l+': Trainingsdaten unvollständig; vorheriges geprüftes Modell beibehalten')
                continue
            # A cache loss must not silently erase the durable coverage baseline.
            errors.append(l+': Trainingshistorie unvollständig und Modellcache fehlt; Markt-Fallback, keine ungeprüfte Neuberechnung')
            quality[l]=prev
            continue
        try:
            previous=prev.get('regimes',{})
            def inc(scope):
                return {k:v['name'] for k,v in previous.items() if v.get('scope')==scope}
            global_m=train(all_rows,target=l,prepared=shared,incumbents=inc('übergreifend'))
            local_m=None if l in CUPS or not rr else train(rr,incumbents=inc('Liga'))
            m=local_m if local_m and local_m['regimes'] else global_m
            if not m or not m['regimes']: raise ValueError('Keine validierte Prognose')
            if local_m:
                for k,v in local_m['regimes'].items(): v['scope']='Liga'; v['state']=local_m['state']
            if global_m:
                for k,v in global_m['regimes'].items(): v['scope']='übergreifend'; v['state']=global_m['state']
            if local_m and local_m['regimes'] and global_m:
                locals_=dict(local_m['regimes']); globals_=global_m['regimes']; m['shared_fallback']={}
                for k in set(locals_)|set(globals_):
                    v,g=locals_.get(k),globals_.get(k)
                    winner=selected_scope(v,g,previous.get(k,{}).get('scope'))
                    m['regimes'][k]=winner
                    # An alternate state remains available for clubs missing local history;
                    # market recipes of either scope already enforce the same validation gate.
                    if g: m['shared_fallback'][k]=g
                    if v and g:
                        winner['scope_comparison']={'Liga':{'validation':v['selected_validation'],'test':v['test']['logloss']},'übergreifend':{'validation':g['selected_validation'],'test':g['test']['logloss']}}
            m['trained_at']=now().isoformat()
            models[l]=m
            quality[l]={'n':count,'last':last,'regimes':{k:{'name':v['name'],'scope':v.get('scope'),'validation':v['selected_validation']} for k,v in m['regimes'].items()}}
        except Exception as e:
            errors.append(f'{l}: Training {type(e).__name__}: {str(e)[:160]}')
            if l in old: models[l]=old[l]; retained.append(l)
            if prev: quality[l]=prev
    if not models: raise RuntimeError('Kein validiertes Modell verfügbar; Veröffentlichung abgebrochen')
    # Preserve the last accepted coverage baseline and recipes even if Actions
    # evicts its binary model cache. No raw third-party data in this manifest.
    atomic_json(QUALITY_PATH,{'schema':1,'window_start':manifest.get('window_start',window_start) if global_loss else window_start,'leagues':quality,'global_count':manifest.get('global_count',len(all_rows)) if global_loss else len(all_rows)})
    obj={'schema':'7.0','models':models,'schedule':schedules,'errors':errors,'trained':now().isoformat(),
         'results':recent_results({l:[r for r in rr if valid(r)] for l,rr in rows.items()}),
         'extra':extra,'registry':registry,'retained':retained}
    temp=path.with_suffix('.tmp'); joblib.dump(obj,temp); temp.replace(path)
    return obj

def live_feed():
    raw,stale=fetch('https://tipsaudit.com/api/v1/predictions',300); obj=json.loads(raw); out=[]
    if not isinstance(obj.get('predictions'),list): raise ValueError('Unerwartetes TipsAudit-Format')
    for r in obj['predictions']:
        l=LLOOK.get(norm(r.get('league'))); t=utc(r.get('kickoff_utc')); h=r.get('home'); a=r.get('away')
        if not l or pd.isna(t) or not h or not a: continue
        h,a=contextual_team(h,l),contextual_team(a,l)
        p=prob([num((r.get('fair_probabilities') or {}).get(k)) for k in ('home','draw','away')]);
        if p is None: p=prob([1/num((r.get('fair_odds') or {}).get(k)) if num((r.get('fair_odds') or {}).get(k))>1 else np.nan for k in ('home','draw','away')])
        observe_club('TipsAudit',h); observe_club('TipsAudit',a)
        out.append(dict(league=l,kickoff=t,home=h,away=a,market=p,round=None,finished=False))
    return out,stale

OPEN_SCHEDULE={'Premier League':('en.1','Europe/London'),'Serie A':('it.1','Europe/Rome'),'La Liga':('es.1','Europe/Madrid'),'Ligue 1':('fr.1','Europe/Paris'),'Bundesliga':('de.1','Europe/Berlin'),'2. Bundesliga':('de.2','Europe/Berlin'),'3. Liga':('de.3','Europe/Berlin')}

def openfootball_schedule(raw,l):
    out=[]; zone=OPEN_SCHEDULE[l][1]; obj=json.loads(raw)
    if not isinstance(obj.get('matches'),list): raise ValueError('OpenFootball Spielplanformat')
    for m in obj['matches']:
        h,a=m.get('team1'),m.get('team2'); day=m.get('date'); clock=m.get('time')
        if not h or not a or not isinstance(day,str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}',day): continue
        unknown=not isinstance(clock,str) or not re.fullmatch(r'\d{1,2}:\d{2}',clock)
        try: kick=pd.Timestamp(day+(' 23:59:59' if unknown else ' '+clock)).tz_localize(zone,ambiguous='raise',nonexistent='raise').tz_convert('UTC')
        except (ValueError,TypeError): continue
        score=m.get('score') or {}; ft=score.get('ft') if isinstance(score,dict) else score
        finished=isinstance(ft,list) and len(ft)==2 and all(np.isfinite(num(x)) for x in ft)
        observe_club('OpenFootball',h); observe_club('OpenFootball',a)
        out.append(dict(data_source='OpenFootball',league=l,kickoff=kick,fixture_date=day,kickoff_unknown=unknown,home=h,away=a,round=m.get('round'),finished=finished,market=None))
    return out

def get_open_schedule(l,t,errors):
    code,_=OPEN_SCHEDULE[l]; y=season_year(t); season=f'{y}-{(y+1)%100:02d}'
    try:
        raw,stale=fetch(f'https://raw.githubusercontent.com/openfootball/football.json/master/{season}/{code}.json',86400)
        if stale: errors.append(l+': OpenFootball Spielplan aus älterem Cache')
        return openfootball_schedule(raw,l)
    except Exception: errors.append(l+': OpenFootball Spielplan nicht verfügbar'); return []

def fixture_day(r):
    zone=OPEN_SCHEDULE.get(r['league'],('', 'Europe/Berlin'))[1]
    return r.get('fixture_date') or str(r['kickoff'].tz_convert(zone).date())

def same_fixture(a,b):
    if team(a['home'])!=team(b['home']) or team(a['away'])!=team(b['away']): return False
    if a.get('kickoff_unknown') or b.get('kickoff_unknown'): return fixture_day(a)==fixture_day(b)
    return abs((a['kickoff']-b['kickoff']).total_seconds())<21600

def usable_fixture(r,t):
    if r.get('finished'): return False
    if r.get('kickoff_unknown'):
        zone=OPEN_SCHEDULE.get(r['league'],('', 'Europe/Berlin'))[1]
        return fixture_day(r)>=str(t.tz_convert(zone).date())
    return r['kickoff']>t

def fill_domestic_schedule(primary,backup,t):
    if not any(usable_fixture(r,t) for r in primary): return backup or primary
    # A primary schedule with a missing game may be complemented by a distinct, exact known pair.
    # Use only domestic leagues (one home/away pairing per season), not knockout competitions.
    known={team(r[k]) for r in primary for k in ('home','away')}
    pairs={(team(r['home']),team(r['away'])) for r in primary}
    out=list(primary)
    for r in backup:
        h,a=team(r['home']),team(r['away'])
        if not usable_fixture(r,t) or h==a or not {h,a}<=known or (h,a) in pairs: continue
        # Possible rescheduling or duplicate aliases: don't create two matches of a club within 36 hours.
        if any(usable_fixture(z,t) and abs((z['kickoff']-r['kickoff']).total_seconds())<36*3600 and {h,a}&{team(z['home']),team(z['away'])} for z in out): continue
        z=r.copy()
        # Normalize numeric round labels only when primary uses numeric rounds.
        if isinstance(z.get('round'),str) and re.fullmatch(r'Matchday \d+',z['round']) and any(isinstance(v.get('round'),(int,np.integer)) for v in primary): z['round']=int(z['round'].split()[-1])
        out.append(z); pairs.add((h,a))
    return out

def select_fixtures(feed,schedule,t):
    allrows=[]
    for l in LEAGUES:
        f=[r for r in feed if r['league']==l and usable_fixture(r,t) and (l not in CUPS or named_cup_fixture(r))]
        official=[r for r in schedule.get(l,[]) if l not in CUPS or named_cup_fixture(r)]
        unplayed=[r for r in official if usable_fixture(r,t)]
        group=[]
        for r in unplayed:
            if any(same_fixture(r,z) for z in group): continue
            r=r.copy(); candidates=[z for z in f if same_fixture(z,r)]
            quoted=[z['market'] for z in candidates if z.get('market') is not None]
            r['market']=quoted[0] if quoted and all(np.allclose(quoted[0],q,rtol=0,atol=1e-8) for q in quoted) else None
            r['market_match_count']=len(candidates); r['official']=True
            dated=[z['kickoff'] for z in candidates if not z.get('kickoff_unknown')]
            if dated and len(set(dated))==1 and r.get('kickoff_unknown'):
                r['kickoff']=dated[0]; r['kickoff_unknown']=False
            if not candidates:
                possible=[z for z in f if fixture_day(z)==fixture_day(r) and ((team(z['home'])==team(r['home'])) != (team(z['away'])==team(r['away'])))]
                if len(possible)==1: r['market_alias_hint']=possible[0]['home']+' – '+possible[0]['away']
            group.append(r)
        # Feed fallback even if the cached schedule contains only past matches.
        # If any fixture is potentially the same game, retain the higher-priority schedule rather than guessing.
        known_names={team(z[k]) for z in official for k in ('home','away')}
        for r in f:
            if any(same_fixture(r,z) for z in group): continue
            if any(abs((r['kickoff']-z['kickoff']).total_seconds())<36*3600 and {team(r['home']),team(r['away'])}&{team(z['home']),team(z['away'])} for z in group): continue
            # On the same day a higher-priority fixture with two unknown aliases may be a duplicate.
            if any(fixture_day(r)==fixture_day(z) for z in unplayed) and not {team(r['home']),team(r['away'])}<=known_names: continue
            group.append({**r,'official':False,'data_source':'TipsAudit'})
        group.sort(key=lambda r:r['kickoff']); seen=set(); first=None; last=None; cut=False
        active=[r for r in official if not r.get('finished') and not r.get('kickoff_unknown') and t-pd.Timedelta(hours=4)<r['kickoff']<=t]
        earliest=min(active,key=lambda r:r['kickoff']) if active else (group[0] if group else {})
        rnd=earliest.get('round')
        if rnd is not None:
            def round_key(v):
                if l in CUPS: return cup_round_key(v)
                if l in OPEN_SCHEDULE:
                    m=re.fullmatch(r'(?:matchday |round )?(\d+)',str(v).lower())
                    if m: return int(m.group(1))
                return v
            key=round_key(rnd)
            days=[fixture_day(r) for r in group if round_key(r.get('round'))==key]
            for r in group:
                r['current']=round_key(r.get('round'))==key or (r.get('round') is None and bool(days) and min(days)<=fixture_day(r)<=max(days))
        else:
            for r in group:
                h,a=team(r['home']),team(r['away']); k=r['kickoff']
                if first is None: first=k
                if last is not None and (k-last>pd.Timedelta(hours=36) or k-first>pd.Timedelta(days=5) or h in seen or a in seen): cut=True
                r['current']=not cut; seen.update([h,a]); last=k
        allrows.extend(group)
    return sorted(allrows,key=lambda r:r['kickoff'])

# OpenLigaDB is an open, community-maintained schedule source (ODbL).
# Names/shortcuts verified for 2026/27; later seasons are discovered by exact name.
OL_CUP_NAMES={'DFB-Pokal':{'dfb pokal','dfb cup'},'Champions League':{'champions league','uefa champions league'},'Europa League':{'europa league','uefa europa league'},'Conference League':{'conference league','uefa conference league','europa conference league','uefa europa conference league'}}

def ol_cup_catalog(raw,year):
    obj=json.loads(raw); out=defaultdict(set)
    if not isinstance(obj,list): raise ValueError('OpenLigaDB Katalogformat')
    for r in obj:
        if not isinstance(r,dict) or str(r.get('leagueSeason'))!=str(year): continue
        sport=r.get('sport') or {}
        if sport.get('sportId')!=1: continue
        name=norm(re.sub(r'\s+\d{4}\s*[/–-]\s*\d{2,4}\s*$','',str(r.get('leagueName',''))))
        code=r.get('leagueShortcut')
        if not isinstance(code,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',code): continue
        for l,names in OL_CUP_NAMES.items():
            if name in names: out[l].add(code)
    return {l:sorted(v) for l,v in out.items()}

def named_cup_fixture(r):
    # Never publish undrawn opponents or placeholder teams as real fixtures.
    for k in ('home','away'):
        name=norm(r.get(k,''))
        if not name or name in ('none','nan','tbd','tba','n n','offen','unbekannt','noch offen','unknown','bye','freilos','placeholder'): return False
        if re.match(r'^(?:sieger|verlierer|gewinner|winner|loser|platz|rank|team|mannschaft|qualifikant|qualifier|playoff winner|play off winner|runner up|group winner)(?: |$)',name): return False
    return team(r['home'])!=team(r['away'])

def cup_round_key(v):
    if v is None: return None
    n=norm(v)
    m=re.fullmatch(r'(?:(?:league phase|group stage|ligaphase|gruppenphase|regular season) )?(?:(?:matchday|round|spieltag) )?(\d+)(?: spieltag)?',n)
    if m: return int(m.group(1))
    return n

def next_cup_batch(rows,t):
    upcoming=sorted([r for r in rows if named_cup_fixture(r) and usable_fixture(r,t)],key=lambda r:r['kickoff'])
    if not upcoming: return []
    first=upcoming[0]; key=cup_round_key(first.get('round'))
    if key is not None:
        return [r for r in upcoming if cup_round_key(r.get('round'))==key]
    return [r for r in upcoming if r['kickoff']-first['kickoff']<=pd.Timedelta(days=3)]

def merge_cup_schedule(primary,backup,t):
    # Prefer the source with the earliest announced round, then the greater number
    # of fixtures in that round. Do not mix two different round numbering schemes.
    p=[r for r in primary if named_cup_fixture(r)]; b=[r for r in backup if named_cup_fixture(r)]
    pn,bn=next_cup_batch(p,t),next_cup_batch(b,t)
    if not pn: return b if bn else p
    if not bn: return p
    if bn[0]['kickoff']<pn[0]['kickoff']-pd.Timedelta(days=3): return b
    if pn[0]['kickoff']<bn[0]['kickoff']-pd.Timedelta(days=3): return p
    # When both sources describe the same window, use the fuller schedule as base.
    if len(bn)>len(pn): p,b,pn,bn=b,p,bn,pn
    out=list(p); known={team(r[k]) for r in p for k in ('home','away')}
    for r in bn:
        h,a=team(r['home']),team(r['away'])
        if not {h,a}<=known or any(same_fixture(r,z) for z in out): continue
        if any(usable_fixture(z,t) and abs((z['kickoff']-r['kickoff']).total_seconds())<72*3600 and {h,a}&{team(z['home']),team(z['away'])} for z in out): continue
        # Only supplement the same round window, with the primary round label.
        if abs((r['kickoff']-pn[0]['kickoff']).total_seconds())<=3*86400:
            out.append({**r,'round':pn[0].get('round')})
    return out

def refresh_cup_schedules(schedule,t,errors):
    year=season_year(t); catalog={}
    try:
        raw,stale=fetch('https://api.openligadb.de/getavailableleagues',21600)
        catalog=ol_cup_catalog(raw,year)
        if stale: errors.append('OpenLigaDB Pokalkatalog aus älterem Cache')
    except Exception: errors.append('OpenLigaDB Pokalkatalog nicht verfügbar')
    # Verified current-season shortcuts also cover catalog lag or outages.
    if year==2026:
        for l,code in {'DFB-Pokal':'dfb','Champions League':'ucl','Europa League':'uel2026','Conference League':'uecl2026'}.items():
            catalog.setdefault(l,[])
            if code not in catalog[l]: catalog[l].insert(0,code)
    for l in LEAGUES:
        if l not in CUPS: continue
        primary=schedule.get(l,[])
        for code in catalog.get(l,[])[:3]:
            try:
                raw,stale=fetch(f'https://api.openligadb.de/getmatchdata/{code}/{year}',1800)
                _,backup=openliga(raw,l,source='OpenLigaDB: '+l+' ('+code+')')
                blocked=source_conflicts(club_registry())
                backup=[r for r in backup if not row_conflicted(r,blocked) and season_year(r['kickoff'])==year and named_cup_fixture(r)]
                if stale: errors.append(l+': OpenLigaDB Pokalspielplan aus älterem Cache')
                if next_cup_batch(backup,t): primary=merge_cup_schedule(backup,primary,t)
            except Exception: errors.append(l+': OpenLigaDB Spielplan '+code+' nicht verfügbar')
        schedule[l]=primary
    # Refresh PitchAPI only when the independent schedule has no future round or
    # appears incomplete in the UEFA league phase. No new API key is required.
    needed=[]
    for l in CUPS:
        batch=next_cup_batch(schedule.get(l,[]),t)
        phase=cup_round_key(batch[0].get('round')) if batch else None
        round_count=len({(team(r['home']),team(r['away'])) for r in schedule.get(l,[]) if named_cup_fixture(r) and cup_round_key(r.get('round'))==phase})
        if not batch or (l!='DFB-Pokal' and isinstance(phase,int) and phase<= (6 if l=='Conference League' else 8) and round_count<18): needed.append(l)
    if not needed: return
    f=OptionalFeed(PITCH_BASE,PITCH_KEY,'X-API-KEY',5)
    if not f.key: return
    try: cat=pitch_catalog(f.get('/leagues',ttl=86400*7))
    except Exception: errors.append('PitchAPI Pokalspielplan: Katalog nicht verfügbar'); return
    for l in sorted(needed):
        if l not in cat: continue
        try:
            ms=pitch_list(f,l,cat[l],year,ttl=1800)
            blocked=source_conflicts(club_registry())
            backup=[m for m in ms if m['status'] in ('not_started','started','finished') and season_year(m['kickoff'])==year and named_cup_fixture(m) and not row_conflicted(m,blocked)]
            schedule[l]=merge_cup_schedule(schedule.get(l,[]),backup,t)
        except Exception: errors.append(l+': PitchAPI Pokalspielplan nicht verfügbar')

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
    # Keep the existing primary feed when it contains future fixtures; otherwise use open public schedule data.
    active_registry={'conflicts':obj.get('registry',{}).get('conflicts',[])+club_registry().get('conflicts',[])}
    blocked=source_conflicts(active_registry)
    for l in LEAGUES:
        schedule[l]=[r for r in schedule.get(l,[]) if not row_conflicted(r,blocked)]
        if l in OPEN_SCHEDULE:
            # OpenLigaDB has complete German schedules when reachable. For other domestic leagues,
            # also check the public fallback for gaps; do not depend on betting-market availability.
            if l not in GER or not any(usable_fixture(r,t) for r in schedule[l]):
                backup=get_open_schedule(l,t,errors)
                if any(usable_fixture(r,t) for r in backup):
                    before=sum(usable_fixture(r,t) for r in schedule[l])
                    schedule[l]=fill_domestic_schedule(schedule[l],backup,t)
                    after=sum(usable_fixture(r,t) for r in schedule[l])
                    if after>before: errors.append(l+': Ersatzspielplan OpenFootball ('+str(after-before)+' zusätzliche Begegnungen)')
    refresh_cup_schedules(schedule,t,errors)
    # Re-check conflicts after new source observations, before matching odds.
    blocked=source_conflicts({'conflicts':obj.get('registry',{}).get('conflicts',[])+club_registry().get('conflicts',[])})
    for l in LEAGUES: schedule[l]=[r for r in schedule.get(l,[]) if not row_conflicted(r,blocked)]
    fixtures=select_fixtures([] if stale else feed,schedule,t); rows=[]
    for l in ('Champions League','Europa League','Conference League'):
        batch=[r for r in fixtures if r['league']==l and r.get('current')]
        phase=cup_round_key(batch[0].get('round')) if batch else None
        if isinstance(phase,int) and phase<= (6 if l=='Conference League' else 8):
            pairs={(team(r['home']),team(r['away'])) for r in schedule.get(l,[]) if named_cup_fixture(r) and cup_round_key(r.get('round'))==phase}
            pairs.update((team(r['home']),team(r['away'])) for r in batch)
            if len(pairs)<18: errors.append(f'{l}: Spieltag möglicherweise unvollständig ({len(pairs)}/18 Begegnungen; Ligaphase)')
    for l in LEAGUES:
        if not any(r['league']==l for r in fixtures): errors.append(l+': Keine bevorstehenden Begegnungen in den verfügbaren Spielplanquellen; Spielpause oder Datenlücke möglich')
    context=live_context(obj,[r for r in fixtures if not r.get('kickoff_unknown')],errors)
    registry=merge_registry(read_registry(),merge_registry(obj.get('registry',{}),club_registry()))
    registry['conflicts']=obj.get('registry',{}).get('conflicts',[])+club_registry().get('conflicts',[])
    ambiguous={team(n) for c in registry.get('conflicts',[]) if c['source']=='Wettbewerbsabgleich' for n in c['names']}
    live_blocked=source_conflicts(registry)
    for r in fixtures:
        m=obj.get('models',{}).get(r['league']); p=r['market'] if not stale else None; market=p; shadow=None; source='Marktreferenz (Rückfall)' if p is not None else 'Keine ausreichenden Daten'
        issues=[]; counts=[0,0]; shadow_counts=[0,0]; scope=None; market_weight=1. if market is not None else None
        if r.get('kickoff_unknown'): issues.append('Anstoßzeit noch nicht bekannt; keine Live-Auswertung')
        if p is None:
            issues.append('Marktdaten veraltet' if stale else ('Mehrdeutige Marktdaten-Zuordnung' if r.get('market_match_count',0)>1 else 'Keine zugeordnete Marktreferenz'))
            if r.get('market_alias_hint'): issues.append('Möglicher Namensabgleich (ungeprüft): '+r['market_alias_hint'])
        if {team(r['home']),team(r['away'])}&ambiguous:
            issues.append('Vereinszuordnung mehrdeutig (länderübergreifender Identitätskonflikt)'); m=None; p=None; market=None
        elif row_conflicted(r,live_blocked):
            issues.append('Spielplanquelle mehrdeutig; Begegnung nicht sicher verknüpfbar'); m=None; p=None; market=None
        else:
            other=[a for a,names in live_blocked.items() if {team(r['home']),team(r['away'])}&names]
            if other: issues.append('ID-Konflikt in anderer Quelle ('+', '.join(sorted(other))+'); eindeutige Daten bleiben nutzbar')
        if m:
            all_states=[m['state']]+[v.get('state',m['state']) for v in list(m['regimes'].values())+list(m.get('shared_fallback',{}).values())]
            counts=[max(st.t.get(club_id(r[x]),{}).get('games',0) for st in all_states) for x in ('home','away')]
            def choose_mode(k):
                nonlocal counts
                options=[m['regimes'].get(k),m.get('shared_fallback',{}).get(k)]
                for mode in options:
                    if not mode: continue
                    state=mode.get('state',m['state']); games=[state.t.get(club_id(r[x]),{}).get('games',0) for x in ('home','away')]
                    counts=[max(a,b) for a,b in zip(counts,games)]
                    if min(games)>=5: return mode,state
                return None,None
            no_market,ss=choose_mode('False')
            if no_market:
                shadow_counts=[ss.t.get(club_id(r[z]),{}).get('games',0) for z in ('home','away')]
                sx=ss.features(r['home'],r['away'],t.normalize(),None,r['league'])[None,:-3]
                try: shadow=prob(predict_model(no_market['model'],no_market['name'],sx)[0])
                except (ValueError,TypeError,FloatingPointError,IndexError) as e:
                    issues.append('Modell ohne Markt nicht auswertbar: '+type(e).__name__)
            mode,state=choose_mode(str(p is not None))
            if mode:
                x=state.features(r['home'],r['away'],t.normalize(),p,r['league'])[None,:]
                if p is None: x=x[:,:-3]
                try: q=prob(predict_model(mode['model'],mode['name'],x)[0])
                except (ValueError,TypeError,FloatingPointError,IndexError) as e:
                    q=None; issues.append('Modell nicht auswertbar: '+type(e).__name__)
                if q is not None:
                    counts=[state.t.get(club_id(r[z]),{}).get('games',0) for z in ('home','away')]
                    p=q; scope=mode.get('scope','Liga'); source='Automatische Auswahl: '+mode['name']+' · '+scope
                    if market is not None and mode['name'].startswith('Mix/'):
                        market_weight=float(1.-recipe_parts(mode['name'])[2]*low_history_weight(x[:,:-3])[0])
                elif p is None and shadow is not None: p=shadow; counts=shadow_counts; scope=no_market.get('scope','Liga'); source='Validiertes Modell ohne Marktdaten · '+scope
            elif p is None and shadow is not None: p=shadow; counts=shadow_counts; scope=no_market.get('scope','Liga'); source='Validiertes Modell ohne Marktdaten · '+scope
            if min(counts)<5:
                for name,n in zip((r['home'],r['away']),counts):
                    if n<5: issues.append(f'{name}: {n} historische Spiele zugeordnet (mind. 5 erforderlich; Vereinsname oder Datenabdeckung prüfen)')
            elif mode is None: issues.append('Kein validiertes Modell für diese Datenlage')
        elif not ({team(r['home']),team(r['away'])}&ambiguous) and not row_conflicted(r,live_blocked): issues.append('Kein validiertes Wettbewerbsmodell')
        if p is None: source='Keine ausreichenden Daten: '+'; '.join(issues)
        # Evidence level, not a statistical confidence interval.
        if market is None and min(counts)<12 and p is not None: issues.append('Geringe Historie – Prognose mit erhöhter Unsicherheit')
        if market is None and 'Prior' in source: issues.append('Nur Wettbewerbsbasis, kein überzeugendes individuelles Modell')
        if p is not None and market is not None and float(np.max(np.abs(p-market)))>.10: issues.append('Abweichung zur Marktreferenz über 10 Prozentpunkte')
        rows.append(dict(league=r['league'],home=r['home'],away=r['away'],kickoff=r['kickoff'].isoformat(),round=r['round'],official=r['official'],current=r['current'],fixture_source=r.get('data_source',''),fixture_date=fixture_day(r),kickoff_unknown=bool(r.get('kickoff_unknown')),p=p.tolist() if p is not None else None,market=market.tolist() if market is not None and not stale else None,shadow=shadow.tolist() if shadow is not None else None,context=context.get(archive_key(r['league'],r['kickoff'].date(),r['home'],r['away']),[None]*6),source=source,club_ids=[club_id(r['home']),club_id(r['away'])],historical_counts=counts,shadow_counts=shadow_counts,scope=scope,diagnostics=issues,market_available=market is not None,market_weight=market_weight if market is not None else None))
    report={l:{'n':m['n'],'xg_n':m['xg_n'],'last':m['last'],'trained_at':m.get('trained_at'),'retained':l in obj.get('retained',[]),'regimes':{k:{kk:vv for kk,vv in v.items() if kk not in ('model','state')} for k,v in m['regimes'].items()}} for l,m in obj.get('models',{}).items()}
    finished_at=now()
    rows=[r for r in rows if utc(r['kickoff'])>finished_at]
    for l in LEAGUES:
        rr=[r for r in rows if r['league']==l and r['current']]
        print(f'{l}: Spieltagsauswahl {len(rr)} Spiele, {sum(r["p"] is not None for r in rr)} Prognosen, {sum(r["kickoff_unknown"] for r in rr)} ohne genaue Anstoßzeit',flush=True)
        for r in rr:
            if r['p'] is None:
                print(f'  Fehlende Quote: {r["home"]} – {r["away"]} | Historie {r["historical_counts"]} | '+ '; '.join(r['diagnostics']),flush=True)
    return {'version':'7.0','updated':finished_at.isoformat(),'trained':obj.get('trained'),'rows':rows,'report':report,'errors':errors,'market_stale':stale,'extra_coverage':obj.get('extra',{}).get('counts',{}),'open_archive':obj.get('extra',{}).get('open_archive',{}),'market_history':obj.get('extra',{}).get('market_history',{}),'club_registry':registry,'optional_status':{'pitch':bool(os.getenv(PITCH_KEY)), 'cup':bool(os.getenv(SPORT_KEY)),'injury':bool(os.getenv(PRO_KEY))}}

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

def normalize_archive_key(k):
    parts=k.split('|')
    if len(parts) not in (4,5): return k
    parts[2]=team(parts[2]); parts[3]=team(parts[3]); return '|'.join(parts)

def read_registry():
    p=ROOT/'state'/'clubs.json'
    try: return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    except (ValueError,OSError): return {}

def merge_registry(old,new):
    # The registry is diagnostic, not a fuzzy matching engine. Conflicts are visible and never automatically merged.
    clubs={}
    for reg in (old,new):
        for _,v in reg.get('clubs',{}).items():
            k=club_id(v['canonical']); item=clubs.setdefault(k,{'canonical':team(v['canonical']),'observations':[]})
            for o in v['observations']:
                if o not in item['observations']: item['observations'].append(o)
    ids=defaultdict(set)
    for k,v in clubs.items():
        for o in v['observations']:
            if o['id'] is not None: ids[(o['source'],o['id'])].add(v['canonical'])
    conflicts=[{'source':a,'id':b,'names':sorted(v)} for (a,b),v in ids.items() if len(v)>1]
    by_name=defaultdict(set)
    for (source,ident),names in ids.items():
        for name in names: by_name[(source,name)].add(ident)
    conflicts.extend({'source':a,'id':None,'names':[b]} for (a,b),v in by_name.items() if len(v)>1 and not same_name_ids_ok(a,b,v))
    for reg in (old,new):
        for c in reg.get('conflicts',[]):
            names=sorted({team(n) for n in c['names']})
            if len(c['names'])>1 and len(names)==1: continue
            if c['source']=='OpenLigaDB' and len(names)==1 and names[0] in OL_ID_VARIANTS and not any(x['source']=='OpenLigaDB' and names[0] in x['names'] for x in conflicts): continue
            c={**c,'names':names}
            if c not in conflicts: conflicts.append(c)
    return {'version':1,'clubs':clubs,'conflicts':conflicts}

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
def live_candidate(e,name):
    base=prob(e.get('base',e.get('p'))); market=prob(e.get('market')); shadow=prob(e.get('shadow'))
    if base is None: return None
    if name=='Basis': return base
    if name=='Markt': return market
    if name.startswith('Temp/'):
        return temperature(base[None,:],float(name.split('/')[1]))[0]
    if name.startswith('Mix/'):
        if market is None or shadow is None: return None
        w=float(name.split('/')[1]); games=min(e.get('shadow_counts',e.get('historical_counts',[0,0])))
        alpha=w*games/(games+12.)
        return prob((1-alpha)*market+alpha*shadow)
    return None

def learn_live(entries,t):
    # Only prospective V7 records. Earlier versions' frozen predictions remain
    # in the scoreboard, but cannot calibrate a changed prediction architecture.
    es=[e for e in entries.values() if e.get('model_version')=='7.0' and 'y' in e and
        prob(e.get('base')) is not None and utc(e.get('settled'))<t]
    out={}; summary={}
    for horizon in ('early','late'):
        for market_ok in (False,True):
            key=horizon+(' / Markt' if market_ok else ' / ohne Markt')
            group=sorted([e for e in es if e.get('horizon','early')==horizon and
                          (prob(e.get('market')) is not None)==market_ok and
                          (not market_ok or prob(e.get('shadow')) is not None)],key=lambda e:utc(e['captured']))
            n=len(group); summary[key]={'n':n,'active':False,'required':200,
                                       'method':'Prospektive V7-Prognosen; zwei zeitliche Validierungsfenster, jüngste 20 % nur Bericht'}
            if n<200: continue
            # Calibration recipes have no fitted coefficients; choose only from
            # predeclared convex mixes or temperatures, on chronological windows.
            cuts=[utc(group[int(n*f)]['captured']) for f in (.40,.60,.80)]
            folds=[[e for e in group if lo<=utc(e['captured'])<hi and utc(e['settled'])<hi] for lo,hi in zip(cuts[:-1],cuts[1:])]
            holdout=[e for e in group if utc(e['captured'])>=cuts[-1]]
            if min([len(g) for g in folds]+[len(holdout)])<25: continue
            candidates=['Basis','Markt']+[f'Mix/{w}' for w in MARKET_WEIGHTS] if market_ok else ['Basis']+[f'Temp/{x}' for x in (.9,1.15,1.3,1.5)]
            def score_group(g,name):
                return metrics([e['y'] for e in g],[live_candidate(e,name) for e in g])
            fs={name:[score_group(g,name)['logloss'] for g in folds] for name in candidates}
            scores={name:float(np.average(v,weights=[len(g) for g in folds])) for name,v in fs.items()}
            selection=select_recipe(scores,fs,'Basis')
            # Market-aware challengers must not be worse than market on the same
            # validation windows. Final holdout remains reporting only.
            if market_ok and selection not in ('Basis','Markt') and not stable_improvement(selection,'Markt',fs):
                selection='Markt' if stable_improvement('Markt','Basis',fs) else 'Basis'
            base_test=score_group(holdout,'Basis')
            chosen_test=score_group(holdout,selection)
            summary[key].update({'selection':selection,'validation':scores,'test_base':base_test['logloss'],
                                 'test_selected':chosen_test['logloss'],'test_n':len(holdout),'test_ece':chosen_test['ece']})
            if selection!='Basis': summary[key]['active']=True; out[(horizon,market_ok)]=selection
    return out,summary

def horizon_at(t,k):
    delta=(k-t).total_seconds()/60
    return 'late' if 5<=delta<60 else 'early' if 60<=delta<=1440 else None

def apply_live_learning(payload,arc):
    t=utc(payload['updated']); entries=arc['predictions']; models,summary=learn_live(entries,t)
    for r in payload['rows']:
        r['base']=r.get('p'); horizon=None if r.get('kickoff_unknown') else horizon_at(t,utc(r['kickoff']))
        if horizon is None or r['base'] is None: continue
        name=models.get((horizon,prob(r.get('market')) is not None))
        if not name: continue
        p=live_candidate(r,name)
        if p is not None:
            r['p']=p.tolist(); r['source']='Adaptives Live-Modell ('+horizon+') · '+name
            if name=='Markt': r['market_weight']=1.
            elif name.startswith('Mix/'):
                games=min(r.get('shadow_counts',r.get('historical_counts',[0,0]))); r['market_weight']=1-float(name.split('/')[1])*games/(games+12.)
    payload['calibration']=summary
    return payload


ARCHIVE=ROOT/'state'/'history.json'
def update_archive(payload,results,path=ARCHIVE):
    # The first available forecast in the 1–24 h window is frozen; no retrospective replacement.
    arc=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'version':1,'source_attribution':'https://tipsaudit.com/ ; https://github.com/tipsaudit/track-record-public (CC BY 4.0) ; https://football-data.co.uk/ ; https://www.openligadb.de/ ; https://pitchapi.dev/ ; https://www.api-football.com/ ; https://sportsapipro.com/ ; https://touchlinewire.com/ ; https://github.com/openfootball/football.json ; https://github.com/ddzyx/xgmind-football-xg-dataset ; '+UEFA_SABAH_SOURCE,'predictions':{},'training':{}}
    if arc.get('version')!=1: raise ValueError('Unbekannte Archivversion')
    arc['source_attribution']='https://tipsaudit.com/ ; https://github.com/tipsaudit/track-record-public (CC BY 4.0) ; https://football-data.co.uk/ ; https://www.openligadb.de/ ; https://pitchapi.dev/ ; https://www.api-football.com/ ; https://sportsapipro.com/ ; https://touchlinewire.com/ ; https://github.com/openfootball/football.json ; https://github.com/ddzyx/xgmind-football-xg-dataset ; '+UEFA_SABAH_SOURCE
    t=utc(payload['updated']); entries=arc['predictions']; history=arc['training']
    existing_keys={normalize_archive_key(k) for k in entries}
    try: payload=apply_live_learning(payload,arc)
    except (ValueError,TypeError,FloatingPointError):
        payload['calibration']={}; payload.setdefault('errors',[]).append('Live-Kalibrierung derzeit nicht auswertbar')
    for r in payload['rows']:
        kick=utc(r['kickoff'])
        if pd.isna(kick) or r.get('kickoff_unknown'): continue
        horizon=horizon_at(t,kick)
        if horizon is None: continue
        p=prob(r.get('p'))
        if p is None: continue
        base_key=archive_key(r['league'],kick.date(),r['home'],r['away'])
        k=base_key if horizon=='early' else base_key+'|late'
        if normalize_archive_key(k) in existing_keys: continue
        existing_keys.add(normalize_archive_key(k))
        market=prob(r.get('market'))
        entries[k]={'league':r['league'],'home':r['home'],'away':r['away'],'kickoff':kick.isoformat(),'captured':t.isoformat(),'p':p.tolist(),'market':market.tolist() if market is not None else None,'source':r['source'],'trained':payload.get('trained'),'model_version':'7.0','historical_counts':r.get('historical_counts',[0,0]),'shadow_counts':r.get('shadow_counts',[0,0]),'base':r.get('base',r.get('p')),'shadow':r.get('shadow'),'context':r.get('context',[None]*8),'horizon':horizon,'result_key':base_key}
    for k,e in entries.items():
        result_key=normalize_archive_key(e.get('result_key',k))
        if 'y' not in e and result_key in results and t>=utc(e['kickoff'])+pd.Timedelta(hours=3):
            e['y']=int(results[result_key]); e['settled']=t.isoformat()
    trained=payload.get('trained')
    if trained and trained not in history:
        history[trained]={l:{'n':r['n'],'xg_n':r['xg_n'],'retained':r.get('retained',False),'trained_at':r.get('trained_at'),'regimes':{k:{'name':v['name'],'test':v['test'],'market_test':v.get('market_test'),'test_from':v.get('test_from'),'validation':v['validation'],'validation_folds':v.get('validation_folds',1),'selected_validation':v.get('selected_validation'),'decision':v.get('decision'),'model_weight_ceiling':v.get('model_weight_ceiling'),'scope':v.get('scope','Liga'),'scope_comparison':v.get('scope_comparison',{})} for k,v in r['regimes'].items()}} for l,r in payload['report'].items()}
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
        trio=[e for e in done if e.get('model_version')=='7.0' and prob(e.get('shadow')) is not None and prob(e.get('market')) is not None]
        live[l]['v7_matched']={'n':len(trio),'combined':score(trio,'p'),'independent':score(trio,'shadow'),'market':score(trio,'market')}
    payload['late_report']={l:{'captured':sum(e['league']==l and e.get('horizon')=='late' for e in entries.values()),'settled':sum(e['league']==l and e.get('horizon')=='late' and 'y' in e for e in entries.values())} for l in LEAGUES}
    payload['live_report']=live
    payload['training_history']=[{'trained':stamp,'leagues':history[stamp]} for stamp in sorted(history)[-90:]]
    payload['data_quality']={}
    reg=payload.pop('club_registry',{})
    # Persist only derived club identifiers and names/IDs from sources permitting redistribution; other source IDs stay in memory/cache-free model state.
    public_reg={'version':1,'clubs':{k:{'canonical':v['canonical'],'observations':[o for o in v['observations'] if o['source'] in ('OpenLigaDB','Football-Data','PitchAPI','TipsAudit','xGMind','OpenFootball','UEFA') or o['source'].startswith('OpenLigaDB:')]} for k,v in reg.get('clubs',{}).items()},'conflicts':[{ 'source':c['source'],'names':c['names']} for c in reg.get('conflicts',[])]}
    atomic_json(ROOT/'state'/'clubs.json',public_reg)
    for l in LEAGUES:
        rr=[r for r in payload['rows'] if r['league']==l and r['current']]; rep=payload['report'].get(l,{})
        payload['data_quality'][l]={'fixtures':len(rr),'quotes':sum(r.get('p') is not None for r in rr),'identified':sum(min(r.get('historical_counts',[0,0]))>=1 for r in rr),'history':sum(min(r.get('historical_counts',[0,0]))>=5 for r in rr),'market':sum(r.get('market_available',False) for r in rr),'lineups':sum(any(x is not None for x in r.get('context',[None]*8)[2:4]) for r in rr),'injuries':sum(any(x is not None for x in r.get('context',[None]*8)[4:6]) for r in rr),'ratings':sum(any(x is not None for x in r.get('context',[None]*8)[6:8]) for r in rr),'xg_n':rep.get('xg_n',0),'n':rep.get('n',0),'fixture_sources':sorted({r.get('fixture_source','') for r in rr if r.get('fixture_source')}),'unknown_kickoffs':sum(r.get('kickoff_unknown',False) for r in rr),'registry_clubs':len(reg.get('clubs',{})),'registry_conflicts':len({(c['source'],tuple(c['names'])) for c in reg.get('conflicts',[])})}
    # Display the attributed fair market reference and the separate independent model, not bookmaker tips.
    for r in payload['rows']:
        r['context_status']={'lineup': 'bestätigt' if r.get('context',[None]*6)[2:4]==[1,1] else 'prognostiziert/teilweise' if any(x is not None for x in r.get('context',[None]*6)[2:4]) else 'nicht verfügbar','injuries':any(x is not None for x in r.get('context',[None]*6)[4:6])}
        market=prob(r.get('market')); independent=prob(r.get('shadow')); p=prob(r.get('p'))
        r['market_reference']=market.tolist() if market is not None else None
        r['independent_reference']=independent.tolist() if independent is not None else None
        r['market_deviation_pp']=round(100*float(np.max(np.abs(p-market))),1) if p is not None and market is not None else None
        r['data_confidence']='gering' if min(r.get('historical_counts',[0,0]))<12 or 'Prior' in r.get('source','') else ('ohne Markt' if market is None else 'Markt verfügbar')
        for key in ('market','shadow','base','context'): r.pop(key,None)
    return payload

def publish(obj):
    payload=forecast(obj)
    results=dict(obj.get('results',{})); current=tipsaudit_settlements(utc(payload['updated']),payload['errors'])
    # Never settle with contradictory independent result sources.
    conflicts={k for k in current if k in results and current[k]!=results[k]}
    results.update({k:v for k,v in current.items() if k not in conflicts})
    for k in conflicts: results.pop(k,None)
    if conflicts: payload['errors'].append(str(len(conflicts))+' widersprüchliche Ergebniszuordnungen nicht abgerechnet')
    payload=update_archive(payload,results)
    atomic_json(ROOT/'site'/'data.json',payload)

def load():
    p=DATA/'models.joblib'; return joblib.load(p) if p.exists() else {'models':{},'schedule':{},'errors':['Noch kein Modell trainiert']}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=['train','refresh','serve','selftest']); parser.add_argument('--years',type=int,default=10); args=parser.parse_args()
    if args.action=='selftest':
        assert len({club_id(n) for n in ('Deportivo A Coruña','La Coruna','RC Deportivo','Deportivo La Coruna','RC Deportivo La Coruña')})==1
        assert club_id('Deportivo A Coruna')!=club_id('Deportivo Alaves') and club_id('Deportivo Fabril')!=club_id('RC Deportivo')
        assert club_id('AC Mailand')==club_id('AC Milan')
        assert club_id('FC Arsenal')==club_id('Arsenal FC')
        assert club_id('Paris FC')!=club_id('Paris St-Germain')
        assert club_id('Olympiakos Piräus')==club_id('Olympiacos FC')
        assert club_id(contextual_team('Olympiakos','Cyprus First Division'))!=club_id('Olympiakos Piräus')
        assert club_id(contextual_team('Olympiacos',country='Cyprus'))==club_id('Olympiakos Nicosia')
        assert club_id('Sabah')==club_id('Sabah FK')
        assert club_id(contextual_team('Sabah FC','Champions League'))==club_id('Sabah FK')
        assert club_id(contextual_team('Sabah FC',country='Malaysia'))!=club_id('Sabah FK')
        assert club_id('1899 Hoffenheim')==club_id('TSG Hoffenheim')
        # Test both raw xG paths so the Cypriot record cannot contaminate Greek history.
        cyprus_csv=b'league_code,country,league,match_date,home_team,away_team,home_score,away_score,xg_home,xg_away\nQXC-LG-9eef2fe0,Cyprus,1. Division,2020-06-01,Olympiakos,Omonia,1,1,1.1,1.2\n'
        cyprus=xg_context_rows(cyprus_csv)['Cyprus First Division']
        assert team(cyprus[0]['home'])=='olympiakos nicosia'
        assert (utc('2020-06-01'),'olympiakos nicosia','omonia') in xg_index(cyprus_csv)
        # A complete 18-game round is valid; incomplete/knockout rounds are rejected.
        at=pd.Timestamp('2026-12-20T12:00Z')
        synthetic=[]
        for i in range(18):
            synthetic.append({'matchDateTimeUTC':'2026-09-10T18:00Z','team1':{'teamName':'Test FC '+str(i),'teamId':i+1},'team2':{'teamName':'Test FC '+str(i+18),'teamId':i+19},'group':{'groupOrderID':1},'matchIsFinished':True,'matchResults':[{'resultTypeID':2,'pointsTeam1':2,'pointsTeam2':1}]})
        assert len(league_phase_results(json.dumps(synthetic),'Champions League',2026,'Test',at))==18
        assert not league_phase_results(json.dumps(synthetic[:17]),'Champions League',2026,'Test',at)
        assert not league_phase_results(json.dumps(synthetic),'DFB-Pokal',2026,'Test',at)
        assert not league_phase_results(json.dumps([{**v,'group':{'groupOrderID':9}} for v in synthetic]),'Champions League',2026,'Test',at)
        original_fetch_641=globals()['fetch']
        def no_network_641(*args,**kwargs): raise RuntimeError('offline')
        try:
            globals()['fetch']=no_network_641
            uefa_rows=defaultdict(list); add_uefa_history(uefa_rows,[],at); add_uefa_history(uefa_rows,[],at)
            assert len(uefa_rows['Champions League'])==6
            _,_,_,sabah_state=feature_set(uefa_rows['Champions League'],shared=True)
            assert sabah_state.get('Sabah')['games']==6 and sabah_state.get('Sabah FK')['games']==6
            assert sabah_state.get('Sabah FA')['games']==0
        finally:
            globals()['fetch']=original_fetch_641

        match_day=pd.Timestamp('2026-12-20T12:00Z')
        raw=json.dumps({'matches':[{'date':'2026-12-20','team1':'RC Deportivo La Coruña','team2':'Real Madrid CF','round':'Matchday 17'}]})
        game=openfootball_schedule(raw,'La Liga')[0]
        assert game['kickoff_unknown'] and usable_fixture(game,match_day)
        assert not usable_fixture(game,pd.Timestamp('2026-12-21T00:00Z'))
        markets=[{**game,'home':'Deportivo A Coruña','away':'Real Madrid','kickoff':pd.Timestamp('2026-12-20T20:00Z'),'kickoff_unknown':False,'market':np.array([.2,.3,.5])}]
        picked=select_fixtures(markets,{'La Liga':[game]},match_day)
        assert len(picked)==1 and not picked[0]['kickoff_unknown'] and np.allclose(picked[0]['market'],[.2,.3,.5])
        assert np.allclose(select_fixtures(markets*2,{'La Liga':[game]},match_day)[0]['market'],[.2,.3,.5])
        assert select_fixtures(markets+[{**markets[0],'market':np.array([.3,.3,.4])}],{'La Liga':[game]},match_day)[0]['market'] is None
        csv_sample=b'league_code,country,match_date,home_team,away_team,home_score,away_score\nQXC-LG-44b81aab,Norway,2020-06-01,Bodo Glimt,Viking,2,1\nQXC-LG-44b81aab,England,2020-06-01,Fake,Club,9,0\n'
        sample=xg_context_rows(csv_sample)
        assert len(sample['Norway Eliteserien'])==1 and sample['Norway Eliteserien'][0]['hg']==2
        # Promoted club's second-tier records belong to the same shared history.
        earlier={'league':'Segunda División','date':match_day.normalize()-pd.Timedelta(days=1),'home':'La Coruna','away':'Malaga','hg':1,'ag':0,'hs':np.nan,'as_':np.nan,'hst':np.nan,'ast':np.nan,'xh':np.nan,'xa':np.nan,'market':None}
        _,_,_,promotion_state=feature_set([earlier],shared=True)
        assert promotion_state.get('Deportivo A Coruña')['games']==1

        assert team('SV 07 Elversberg')==team('Elversberg') and club_id('HSV')==club_id('Hamburger SV')
        assert club_id('VfB Stuttgart II')!=club_id('VfB Stuttgart')
        d=pd.Timestamp('2020-01-01',tz='UTC'); row=dict(league='2. Bundesliga',date=d,home='Elversberg',away='Hamburg',hg=1,ag=0,hs=3,as_=2,hst=2,ast=1,xh=np.nan,xa=np.nan,market=None)
        X,y,days,st=feature_set([row,{**row,'date':d+pd.Timedelta(days=1),'league':'Bundesliga'}],shared=True)
        assert X[0,1]==0 and X[1,1]==1 and st.get('SV 07 Elversberg')['games']==2
        X2,_,_,_=feature_set([row,{**row,'home':'HSV','away':'Elversberg','hg':0,'ag':2}],shared=True)
        assert X2[0,1]==0 and X2[1,1]==0
        kick=d+pd.Timedelta(days=1); fixture=dict(league='Bundesliga',home='SV 07 Elversberg',away='Hamburger SV',kickoff=kick,round=1,finished=False,market=None)
        feed=[{**fixture,'home':'Elversberg','away':'HSV','market':np.array([.3,.3,.4])}]
        assert np.allclose(select_fixtures(feed,{'Bundesliga':[fixture]},d)[0]['market'],[.3,.3,.4])
        assert club_id('Borussia Dortmund II')!=club_id('Borussia Dortmund')
        assert np.isclose(prob([.2,.3,.5]).sum(),1)
        assert normalize_archive_key('Bundesliga|2020-01-01|sv 07 elversberg|hamburg|late')=='Bundesliga|2020-01-01|elversberg|hamburg|late'
        assert club_id('FC Nürnberg')==club_id('1. FC Nürnberg')
        assert club_id('FC Magdeburg')==club_id('1. FC Magdeburg')
        assert club_id('FC Kaiserslautern')==club_id('Kaiserslautern')
        assert club_id('FC Carl Zeiss Jena')==club_id('Carl Zeiss Jena')
        assert club_id('Paris FC')!=club_id('PSG')
        assert same_name_ids_ok('OpenLigaDB','borussia dortmund ii',{'187','1714'})
        assert not same_name_ids_ok('OpenLigaDB','borussia dortmund ii',{'187','9999'})
        conflict=source_conflicts({'conflicts':[{'source':'API-Football','names':['nurnberg','another club']}]})
        assert not row_conflicted({'home':'Nurnberg','away':'Hamburg','data_source':'Football-Data'},conflict)
        assert row_conflicted({'home':'Nurnberg','away':'Hamburg','data_source':'API-Football'},conflict)
        assert pitch_catalog({'data':{'leagues':[{'id':'l_abc','name':'Ligue 1','country_code':'FRA'},{'id':'l_wrong','name':'Ligue 1','country_code':'DZA'}]}})=={'Ligue 1':'l_abc'}
        past={**fixture,'kickoff':d-pd.Timedelta(days=1),'finished':True}
        assert select_fixtures(feed,{'Bundesliga':[past]},d)[0]['market'] is not None
        raw=json.dumps({'matches':[{'round':'Matchday 15','date':'2027-01-02','team1':'Le Mans FC','team2':'Olympique Lyonnais'}]})
        fr=openfootball_schedule(raw,'Ligue 1'); assert fr[0]['kickoff_unknown'] and fixture_day(fr[0])=='2027-01-02'
        assert len(select_fixtures([],{'Ligue 1':fr},d))==1
        market={**fr[0],'kickoff':pd.Timestamp('2027-01-02T18:00Z'),'kickoff_unknown':False,'market':np.array([.3,.3,.4])}
        picked=select_fixtures([market],{'Ligue 1':fr},d); assert len(picked)==1 and not picked[0]['kickoff_unknown'] and picked[0]['kickoff']==market['kickoff']
        prim=[{**fixture,'home':'Hamburg','away':'Elversberg','kickoff':d+pd.Timedelta(days=10)}]
        backup=[{**fixture,'kickoff':d+pd.Timedelta(days=20)}]
        assert len(fill_domestic_schedule(prim,backup,d))==2
        assert len(fill_domestic_schedule(prim,[{**backup[0],'home':'HSV','away':'Elversberg'}],d))==1
        catalog=json.dumps([{'leagueName':'Europa League 2026/27','leagueSeason':'2026','leagueShortcut':'uel2026','sport':{'sportId':1}},{'leagueName':'UEFA Women’s Champions League 2026/27','leagueSeason':'2026','leagueShortcut':'wrong','sport':{'sportId':1}},{'leagueName':'Champions League 2025/26','leagueSeason':'2025','leagueShortcut':'old','sport':{'sportId':1}}])
        assert ol_cup_catalog(catalog,2026)=={'Europa League':['uel2026']}
        t=pd.Timestamp('2026-12-14',tz='UTC'); k=pd.Timestamp('2027-01-21T20:00Z')
        cup=[dict(league='Europa League',home='Club '+str(i),away='Club '+str(i+18),kickoff=k,round=7,finished=False,market=None,data_source='OpenLigaDB') for i in range(18)]
        # A future round weeks away is still current, even with no market feed.
        assert len([r for r in select_fixtures([],{'Europa League':cup},t) if r['current']])==18
        assert all(r['market'] is None for r in select_fixtures([],{'Europa League':cup},t))
        assert len(merge_cup_schedule(cup[:5],cup,t))==18
        assert len(merge_cup_schedule(cup,cup,t))==18
        assert not named_cup_fixture({**cup[0],'away':'Sieger Spiel 3'})
        assert cup_round_key('League phase - Matchday 7')==7
        assert not select_fixtures([],{'Europa League':[{**cup[0],'away':'TBD'}]},t)
        # Mock actual HTTP boundary; no credentials or remote requests in selftest.
        original_fetch=globals()['fetch']; original_feed=globals()['OptionalFeed']
        def fake_fetch(url,ttl):
            if url.endswith('getavailableleagues'): return catalog,False
            if '/uel2026/' in url:
                return json.dumps([{'matchDateTimeUTC':k.isoformat(),'team1':{'teamName':r['home'],'teamId':i+1},'team2':{'teamName':r['away'],'teamId':i+19},'group':{'groupOrderID':7},'matchIsFinished':False} for i,r in enumerate(cup)]),False
            raise ValueError('fixture unavailable')
        class NoOptionalFeed:
            def __init__(self,*args): self.key=''
        try:
            globals()['fetch']=fake_fetch; globals()['OptionalFeed']=NoOptionalFeed
            schedules={}; refresh_cup_schedules(schedules,t,[])
            assert len(schedules['Europa League'])==18
            assert all(r['data_source']=='OpenLigaDB: Europa League (uel2026)' for r in schedules['Europa League'])
            observe_club('OpenLigaDB',cup[0]['home'],99999)
            assert not row_conflicted(schedules['Europa League'][0],source_conflicts(club_registry()))
        finally:
            globals()['fetch']=original_fetch; globals()['OptionalFeed']=original_feed
        # V7 regression checks: robust recipe gate and probability constraints.
        fs={'base':[.9,.9,.9],'lucky':[.85,.91,.92],'stable':[.89,.89,.89]}
        assert not stable_improvement('lucky','base',fs)
        assert stable_improvement('stable','base',fs)
        assert select_recipe({k:np.mean(v) for k,v in fs.items()},fs,'base')=='stable'
        x=np.zeros((2,33)); x[1,[1,17]]=200
        assert low_history_weight(x)[0]==0 and 0<low_history_weight(x)[1]<1
        assert np.allclose(temperature(np.array([[.2,.3,.5]]),1.2).sum(axis=1),1)
        assert coverage_reduced(189,'2026-12-01',{'n':245,'last':'2026-12-01'})
        assert not coverage_reduced(245,'2026-12-02',{'n':245,'last':'2026-12-01'})
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            z=defaultdict(list)
            z['Bundesliga']=[dict(league='Bundesliga',date=utc('2026-10-01'),home='Test Archive A',away='Test Archive B',hg=2,ag=1,data_source='OpenLigaDB',market=np.array([.5,.2,.3]),hs=np.nan,as_=np.nan,hst=np.nan,ast=np.nan,xh=2.,xa=1.)]
            restore_open_results(z,[],at,root=Path(d))
            empty=defaultdict(list)
            restored=restore_open_results(empty,[],at,root=Path(d))
            assert restored['openliga']['restored']==1 and empty['Bundesliga'][0]['market'] is None
            assert np.isnan(empty['Bundesliga'][0]['xh'])
        print('FairOdds 7.0 selftest OK'); return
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
if __name__=='__main__':
    # Persist classes under importable module name fair, not runner-specific __main__.
    import fair as _entry
    _entry.main()



