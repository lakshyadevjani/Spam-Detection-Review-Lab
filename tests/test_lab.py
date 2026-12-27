import csv
import io
import tempfile
import unittest
from pathlib import Path
from dataset import Record, synthetic_records, challenge_records, deduplicate, load_csv
from model import SpamLab, group_split, phishing_indicators, metrics
from app import create_app

class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab=SpamLab()
        cls.client=create_app(cls.lab).test_client()

    def test_partition(self):
        lab=self.lab
        groups=[{lab.records[i].group for i in ix} for ix in (lab.train_idx,lab.val_idx,lab.test_idx)]
        self.assertEqual([len(x) for x in groups],[36,12,12])
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        again=group_split(lab.records)
        for ix,other in zip((lab.train_idx,lab.val_idx,lab.test_idx),again):
            self.assertEqual(ix.tolist(),other.tolist())
            self.assertEqual({lab.records[i].label for i in ix},{0,1})

    def test_fit_and_weights(self):
        lab=self.lab
        held_group=lab.records[lab.test_idx[0]].group
        records=[Record(r.text+' holdoutmarkerxyz' if r.group==held_group else r.text,r.label,r.group) for r in lab.records]
        marked=SpamLab(records)
        self.assertNotIn('holdoutmarkerxyz',dict(marked.vectorizer.transformer_list)['word'].vocabulary_)
        vals=[v['validation_balanced_accuracy'] for v in lab.report['models'].values()]
        for v,w in zip(vals,lab.weights):
            self.assertAlmostEqual(v/sum(vals),w)

    def test_metrics(self):
        rows=[self.lab.records[i] for i in self.lab.test_idx]
        scores=self.lab.score_many([r.text for r in rows])
        calculated=metrics([r.label for r in rows],[int(x['is_spam']) for x in scores],[x['score'] for x in scores])
        self.assertEqual(calculated,self.lab.report['ensemble'])
        self.assertEqual(self.lab.report['challenge']['n'],len(challenge_records()))
        self.assertTrue(all(0<=x['score']<=1 and len(x['votes'])==5 for x in scores))
        for x in scores:
            self.assertAlmostEqual(x['score'],sum(v['weight'] for v in x['votes'] if v['vote']))
            self.assertEqual(x['is_spam'],x['score']>0.5)

    def test_deduplication(self):
        r=Record('Example message',0,'a')
        self.assertEqual(deduplicate([r,Record(' EXAMPLE  MESSAGE ',0,'a')]),([r],1))
        for duplicate in (Record(r.text,1,'a'),Record(r.text,0,'b')):
            with self.assertRaises(ValueError):deduplicate([r,duplicate])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'local.csv';p.write_text('label,text\nham,Example message\nspam,Other message\n')
            rows,source=load_csv(p)
            self.assertEqual([r.label for r in rows],[0,1])
            self.assertIn('exact-text',source)

    def test_single_and_batch(self):
        text=challenge_records()[8].text
        response=self.client.post('/predict',json={'text':text})
        self.assertEqual(response.status_code,200)
        one=response.json
        self.assertTrue(one['review_recommended'])
        self.assertNotIn(text,response.get_data(as_text=True))
        b=self.client.post('/predict/batch',json={'texts':[text,'See you at class tomorrow.']})
        self.assertEqual(b.status_code,200)
        self.assertEqual(b.json['results'][0],{'row':1,**one})

    def test_csv(self):
        raw=b'text,private\n=1+1,uniqueprivatevalue\n"See you tomorrow.",private2\n'
        res=self.client.post('/predict/csv',data={'file':(io.BytesIO(raw),'sample.csv')})
        self.assertEqual(res.status_code,200)
        self.assertNotIn('uniqueprivatevalue',res.get_data(as_text=True))
        self.assertNotIn('=1+1',res.get_data(as_text=True))
        self.assertEqual(len(list(csv.DictReader(io.StringIO(res.get_data(as_text=True))))),2)
        for raw in (b'nope\nhello\n',b'text,text\na,b\n',b'text\n\xff\n',b'text,extra\na\n',b'text\na,b\n',b'text\n'):
            self.assertEqual(self.client.post('/predict/csv',data={'file':(io.BytesIO(raw),'sample.csv')}).status_code,400)

    def test_invalid_requests(self):
        for obj in ([],{}, {'text':42},{'text':'   '},{'text':'a\x00b'},{'text':'é'*4001},{'text':'\ud800'}):
            self.assertEqual(self.client.post('/predict',json=obj).status_code,400)
        self.assertEqual(self.client.post('/predict',data='{',content_type='application/json').status_code,400)
        self.assertEqual(self.client.post('/predict/batch',json={'texts':['a']*101}).status_code,400)
        self.assertEqual(self.client.post('/predict/batch',json={'texts':['a'*8000]*100}).status_code,413)

    def test_security_headers_and_origin(self):
        res=self.client.get('/')
        self.assertEqual(res.status_code,200)
        self.assertEqual(res.headers['Cache-Control'],'no-store')
        self.assertIn("frame-ancestors 'none'",res.headers['Content-Security-Policy'])
        self.assertEqual(self.client.post('/predict',json={'text':'a'},headers={'Origin':'https://elsewhere.invalid'}).status_code,403)
        self.assertEqual(self.client.get('/health',base_url='http://evil.invalid').status_code,400)
        self.assertEqual(self.client.get('/data/spam.csv').status_code,404)
        self.assertIn('link_shape',[v['code'] for v in phishing_indicators('Please see https://192.0.2.1/example')])

    def test_metrics_and_sample(self):
        self.assertEqual(self.client.get('/health').json['status'],'ok')
        self.assertEqual(self.client.get('/metrics').json,self.lab.report)
        self.assertEqual(self.client.post('/metrics/run').json,{**self.lab.report,'recomputed':False})
        sample=self.client.get('/dataset/sample?n=50').json
        self.assertEqual(sample['n'],12)
        self.assertTrue({r['text'] for r in sample['results']} <= {self.lab.records[i].text for i in self.lab.test_idx})
        self.assertEqual(len(synthetic_records()),360)

if __name__=='__main__':unittest.main()
