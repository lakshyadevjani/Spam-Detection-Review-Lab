import csv
import io
import unittest
from unittest.mock import patch
from app import create_app
from dataset import challenge_records
from model import SpamLab, MODELS

ORIGIN="https://spam-review.example.invalid"


class HostedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab=SpamLab()

    def setUp(self):
        self.app=create_app(self.lab,hosted=True,public_origin=ORIGIN)
        self.client=self.app.test_client()

    def post(self,path,body):
        # Render terminates TLS; Flask sees HTTP with the public hostname.
        return self.client.post(path,json=body,base_url="http://spam-review.example.invalid",headers={"Origin":ORIGIN})

    def test_hosted_template_and_origin_policy(self):
        page=self.client.get("/",base_url=ORIGIN)
        self.assertEqual(page.status_code,200)
        html=page.get_data(as_text=True)
        self.assertEqual(html.count('data-text='),24)
        self.assertIn('readonly',html)
        self.assertIn('Analyze sample batch',html)
        self.assertNotIn('type="file"',html)
        self.assertIn("default-src 'self'",page.headers["Content-Security-Policy"])
        self.assertEqual(self.client.get("/health",base_url=ORIGIN).json["mode"],"hosted-fictional")
        self.assertEqual(self.client.get("/health",base_url="https://evil.invalid").status_code,400)
        self.assertEqual(self.client.post("/predict",json={"sample":"challenge-09"},base_url=ORIGIN).status_code,403)
        for origin in ("https://evil.invalid","null","http://spam-review.example.invalid"):
            self.assertEqual(self.client.post("/predict",json={"sample":"challenge-09"},base_url=ORIGIN,headers={"Origin":origin}).status_code,403)
        self.assertEqual(self.client.post("/predict",json={"sample":"challenge-09"},base_url=ORIGIN,headers={"Origin":ORIGIN,"Sec-Fetch-Site":"cross-site"}).status_code,403)

    def test_each_original_classifier_and_batch_parity(self):
        codes=[f"challenge-{i:02}" for i in range(1,13)]
        reference=self.lab.score_many([r.text for r in challenge_records()])
        batch=self.post("/predict/batch",{"samples":codes})
        self.assertEqual(batch.status_code,200)
        self.assertEqual(batch.json["results"],[{"row":i+1,**r} for i,r in enumerate(reference)])
        one=self.post("/predict",{"sample":"challenge-09"})
        self.assertEqual(one.json,reference[8])
        self.assertEqual(set(v["classifier"] for v in one.json["votes"]),set(MODELS))
        self.assertTrue(one.json["review_recommended"])
        self.assertEqual(self.post("/predict",{"sample":"heldout-12"}).status_code,200)
        self.assertNotIn(challenge_records()[8].text,one.get_data(as_text=True))

    def test_public_upload_input_and_limits(self):
        for obj in ({"text":"not a fictional message"},{"sample":"missing"},{"sample":[]},{"sample":"challenge-09","text":"extra"}):
            self.assertEqual(self.post("/predict",obj).status_code,400)
        for obj in ({"texts":["private text"]},{"samples":[]},{"samples":["challenge-01"]*13},{"samples":["challenge-01"]*2},{"samples":[{}]}):
            self.assertEqual(self.post("/predict/batch",obj).status_code,400)
        self.assertEqual(self.post("/predict/csv",{}).status_code,403)
        self.assertEqual(self.post("/predict",{"sample":"x"*9000}).status_code,413)
        self.assertEqual(self.client.get("/data/spam.csv",base_url=ORIGIN).status_code,404)
        self.assertEqual(self.client.get("/model.py",base_url=ORIGIN).status_code,404)

    def test_metadata_only_export(self):
        result=self.post("/predict/export",{"samples":["challenge-01","challenge-09"]})
        self.assertEqual(result.status_code,200)
        self.assertIn("attachment;",result.headers["Content-Disposition"])
        rows=list(csv.DictReader(io.StringIO(result.get_data(as_text=True))))
        self.assertEqual(len(rows),2)
        self.assertEqual(set(rows[0]),{"row","decision","weighted_vote","review_recommended","indicators"})
        self.assertNotIn(challenge_records()[8].text,result.get_data(as_text=True))

    def test_rate_limit_recovers_without_user_state(self):
        with patch("app.monotonic",return_value=100),patch.object(self.lab,"score_many",return_value=[{"score":0}]):
            for _ in range(120):self.assertEqual(self.post("/predict",{"sample":"challenge-01"}).status_code,200)
            self.assertEqual(self.post("/predict",{"sample":"challenge-01"}).status_code,429)
        with patch("app.monotonic",return_value=160):
            self.assertEqual(self.post("/predict",{"sample":"challenge-01"}).status_code,200)

    def test_deployment_configuration(self):
        for url in (None,"http://test.invalid","https://test.invalid/path","https://user@test.invalid"):
            with self.assertRaises(ValueError):
                create_app(self.lab,hosted=True,public_origin=url)


if __name__=="__main__":unittest.main()
