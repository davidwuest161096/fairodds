import unittest
import numpy as np
import pandas as pd
import fair

class TestFair(unittest.TestCase):
    @staticmethod
    def data(n=900):
        rng=np.random.default_rng(42); rows=[]
        for i in range(n):
            h=i%12; a=(h+1+(i//12)%11)%12
            date=pd.Timestamp('2020-07-01',tz='UTC')+pd.Timedelta(days=i//4)
            x,y=rng.poisson([1.5+h*.06,1.1+a*.04]); market=fair.prob([.43+(h-a)*.012,.27,.30-(h-a)*.012]);
            rows.append(dict(league='Bundesliga',date=date,home=f'Team {h}',away=f'Team {a}',hg=x,ag=y,market=market,hs=10+x,as_=10+y,hst=4+x,ast=4+y,xh=float(x)+.1,xa=float(y)+.1))
        return rows
    def test_math(self):
        p=fair.odds_prob([2.0,3.2,3.8]); self.assertAlmostEqual(p.sum(),1); self.assertTrue((p>0).all()); self.assertIsNone(fair.odds_prob([1,3,4]))
    def test_features_no_same_day_or_future(self):
        rows=self.data(); X,y,days,state=fair.feature_set(rows)
        changed=[r.copy() for r in rows]; changed[-1]['hg']=99; Z,_,_,_=fair.feature_set(changed)
        np.testing.assert_allclose(X,Z,equal_nan=True)
        self.assertEqual(X[0,1],0); self.assertTrue(np.isnan(X[0,13])); self.assertEqual(X[0,15],0)
    def test_train(self):
        rows=self.data(); m=fair.train(rows); self.assertEqual(m['n'],900)
        self.assertEqual(set(m['regimes']),{'True','False'})
        modified=[r.copy() for r in rows];
        for r in modified[-120:]: r['hg']=99
        m2=fair.train(modified)
        for k,r in m['regimes'].items(): self.assertEqual(r['name'],m2['regimes'][k]['name']); self.assertEqual(r['validation'],m2['regimes'][k]['validation'])
        for k,r in m['regimes'].items():
            x=m['state'].features('Team 1','Team 2',pd.Timestamp('2022-01-01',tz='UTC'),np.array([.4,.3,.3]))[None,:]
            if k=='False': x=x[:,:-3]
            p=fair.predict_model(r['model'],r['name'],x)[0]; self.assertAlmostEqual(p.sum(),1); self.assertTrue((p>0).all())
    def test_schedule(self):
        t=pd.Timestamp('2026-12-13 13:00',tz='UTC'); future=t+pd.Timedelta(hours=2)
        f=[dict(league='2. Bundesliga',kickoff=future,home='Hannover 96',away='Hertha Berlin',round=None,finished=False,market=np.array([.4,.3,.3]))]
        sched={'2. Bundesliga':[dict(league='2. Bundesliga',kickoff=future,home='Hannover',away='Hertha BSC',round=15,finished=False,market=None),dict(league='2. Bundesliga',kickoff=future,home='Kiel',away='Darmstadt',round=15,finished=False,market=None)]}
        rows=fair.select_fixtures(f,sched,t); self.assertEqual(len(rows),2); self.assertEqual(sum(r['market'] is not None for r in rows),1); self.assertTrue(all(r['current'] for r in rows))
if __name__=='__main__': unittest.main()
