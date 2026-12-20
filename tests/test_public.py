"""No corporate input files or inference packages required."""
import base64, gzip, json, subprocess, sys, unittest
from pathlib import Path
from fastapi.testclient import TestClient
from app import app

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "frontend/v3"


def read(name):
    return json.loads(gzip.decompress(base64.b64decode((D / (name + '.txt')).read_bytes(),validate=True)))


class Public(unittest.TestCase):
    def test_no_mutation(self):
        with TestClient(app) as client:
            self.assertTrue(client.get('/api/health').json()['ready'])
            for name in ('upload','restore','cache/reset','scores/upload','models','forecast','export','simulate','results','data/info'):
                self.assertEqual(client.get('/api/'+name).status_code,404)
                for method in ('POST','PUT','PATCH','DELETE'):
                    self.assertEqual(client.request(method,'/api/'+name).status_code,405)
            for page in ('/bundle/TAuto.xlsx','/backend/api.py','/results/assignment.csv','/openapi.json','/.git/config','/models/catboost/calibration.json'):
                self.assertEqual(client.get(page).status_code,404)
            for page in ('/','/style.css','/app.js','/v3/meta.txt'):
                self.assertEqual(client.get(page).status_code,200)
        with TestClient(app) as restarted:
            self.assertEqual(restarted.get('/v3/meta.txt').content,(D/'meta.txt').read_bytes())

    def test_server_imports(self):
        subprocess.run([sys.executable,'-c',"""import sys
sys.modules.update({m:None for m in ('numpy','pandas','scipy','torch','catboost','pyarrow','chronos','transformers','sklearn')})
import app
assert set(k for k in sys.modules if k.startswith('backend.')) == {'backend.api'}
"""],check=True)

    def test_scope(self):
        meta=read('meta')
        self.assertEqual((meta['first'],meta['last'],meta['end']),('2025-07-01','2026-11-05','2026-11-06'))
        group=read('all')
        self.assertEqual(sum(group['incoming']),28736)
        self.assertEqual(sum(group['night']),110)
        for k,v in group.items():
            parts=zip(*(read(g)[k] for g in '123456'))
            self.assertEqual(v,[sum(row) for row in parts])
        for tr in 'AB':
            rows=read('rank'+tr)
            self.assertEqual(len(rows),81)
            self.assertEqual(sum(r[0] for d in rows for r in d),3805)
            self.assertEqual(sum(r[2] for d in rows for r in d),315)
            self.assertTrue(all(n>=5 and 0<=p<=1 and 0<=v<=n for d in rows for n,p,v in d))
        self.assertEqual(len(list(D.glob('*.txt'))),225)
        self.assertEqual(sorted(p.name for p in D.parent.iterdir()),['app.js','index.html','style.css','v3'])

    def test_queue(self):
        for w in (0,1,2,3,7):
            grid=read('sim'+str(w))
            self.assertEqual(len(grid),61)
            for n,rows in enumerate(grid):
                for v in rows.values():
                    self.assertTrue(0<=v[0]<=min(v[1],315) and v[1]<=81*n)
                    if w and n==24:
                        self.assertEqual(v[1]+sum(v[3:]),3805)
        self.assertEqual([read('sim0')[24][k][0] for k in ('S1','S4','B')],[163,223,276])
        self.assertEqual([read('sim3')[24][k][0] for k in ('S1','S2','S3','S4','S5','S6','HF')],[293,257,257,263,261,262,294])
        self.assertEqual([read('sim1')[24][k][0] for k in ('S1','S6')],[245,253])

    def test_calendar_and_facts(self):
        count=0
        for g in ['all',*'123456']:
            actual=read(g)
            for target in ['incoming','total','fresh','night','ordinary','done']:
                obs=actual[target]
                for h in (1,3,7,14,30):
                    tab=read(f'{g}-{target}-{h}')
                    self.assertEqual((tab['group'],tab['target'],tab['horizon']),(g,target,h))
                    self.assertEqual(len(obs),len(tab['best']))
                    for i in range(1,len(obs)):
                        y=None
                        if i+h<len(obs):
                            y=100*(obs[i+h] if target in ('total','fresh') else sum(obs[i+1:i+h+1]))
                        self.assertEqual(tab['fact'][i],y)
                        self.assertIsNotNone(tab['series'][tab['best'][i]]['v'][i])
                        if i<128:self.assertIsNone(tab['series']['chronos']['v'][i])
                        if i<128+h+27:self.assertFalse(tab['trained'][i])
                        for name,s in tab['series'].items():
                            z=s['v'][i]
                            if z is None:continue
                            count+=1
                            self.assertGreaterEqual(z,0)
                            if s["lo"][i] is not None:self.assertLessEqual(s['lo'][i],s['hi'][i])
                            if y is None:self.assertIsNone(s['error'][i])
                            else:self.assertLessEqual(abs(s['error'][i]-(z-y)),1)
                            if target=='incoming':self.assertLessEqual(abs(sum(s['path'][i])-z),(h+1)/2)
        self.assertEqual(count,1057651)
