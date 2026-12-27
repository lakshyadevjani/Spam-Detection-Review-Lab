"""Local-first Flask lab. No downloaded pickle/joblib models or submitted-text persistence."""
from __future__ import annotations
import csv
import io
import threading
import os
from collections import deque
from time import monotonic
from urllib.parse import urlsplit
from pathlib import Path
from flask import Flask, Response, abort, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from dataset import MAX_TEXT_BYTES,validate_text,challenge_records
from model import SpamLab

MAX_BATCH=100
MAX_UPLOAD=256_000
ROOT=Path(__file__).resolve().parent

def create_app(lab=None, *, hosted=False, public_origin=None):
    app=Flask(__name__,static_folder="static",template_folder="templates")
    app.config.update(MAX_CONTENT_LENGTH=MAX_UPLOAD,MAX_FORM_MEMORY_SIZE=MAX_UPLOAD,MAX_FORM_PARTS=8,TRUSTED_HOSTS=['127.0.0.1','localhost','[::1]'])
    lab=lab or SpamLab()
    examples={}
    if hosted:
        # Never allow a custom or real-world corpus in the public process.
        if not lab.synthetic:raise ValueError("Hosted mode requires the fictional fixture.")
        origin=urlsplit(public_origin or "")
        if origin.scheme!="https" or not origin.hostname or origin.netloc!=origin.hostname or origin.path or origin.query or origin.fragment:
            raise ValueError("Configure an exact HTTPS public origin.")
        app.config.update(MAX_CONTENT_LENGTH=8192,MAX_FORM_MEMORY_SIZE=8192,
                          TRUSTED_HOSTS=[origin.hostname,"localhost","127.0.0.1","[::1]"])
        for i,row in enumerate(challenge_records(),1):
            examples[f"challenge-{i:02}"]={"title":f"Challenge {i:02}","text":row.text,"label":"spam" if row.label else "ham","batch":True}
        # Balanced selection taken from the held-out split, never training data.
        picks=[lab.records[i] for i in lab.test_idx]
        balanced=[r for label in (0,1) for r in [x for x in picks if x.label==label][:6]]
        for i,row in enumerate(balanced,1):
            examples[f"heldout-{i:02}"]={"title":f"Held-out {i:02}","text":row.text,"label":"spam" if row.label else "ham","batch":False}
    # A single bounded global, in-memory rate window; no client identifiers stored.
    times=deque()
    rate_lock=threading.Lock()
    # Single shared model; bound concurrent inference to avoid CPU/thread saturation.
    gate=threading.BoundedSemaphore(1)

    @app.after_request
    def headers(res):
        res.headers.update({
          "Cache-Control":"no-store","X-Content-Type-Options":"nosniff","X-Frame-Options":"DENY",
          "Referrer-Policy":"no-referrer","Content-Security-Policy":"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
          "Permissions-Policy":"camera=(), microphone=(), geolocation=()"
        })
        return res

    @app.before_request
    def same_origin():
        if request.method=="POST":
            origin=request.headers.get("Origin")
            expected=public_origin if hosted else request.host_url.rstrip("/")
            if request.headers.get("Sec-Fetch-Site")=="cross-site" or (hosted and origin!=expected) or (not hosted and origin and origin.rstrip("/")!=expected):
                return jsonify(error="Cross-origin requests are not allowed."),403

    @app.errorhandler(HTTPException)
    def http_error(e):return jsonify(error=e.name),e.code
    @app.errorhandler(ValueError)
    def invalid(e):return jsonify(error=str(e)),400

    @app.get("/")
    def index():return render_template("index.html",hosted=hosted,examples=examples)
    @app.get("/health")
    def health():return jsonify(status="ok",model="five-classifier-vote",synthetic=lab.synthetic,mode="hosted-fictional" if hosted else "local")
    @app.get("/metrics")
    def metrics():return jsonify(lab.report)
    @app.post("/metrics/run")
    def metrics_run():
        # Compatibility endpoint: immutable evidence; no remote retraining or writes.
        return jsonify(**lab.report,recomputed=False)
    def run(texts):
        if hosted:
            now=monotonic()
            with rate_lock:
                while times and now-times[0]>=60:times.popleft()
                if len(times)>=120:abort(429)
                times.append(now)
        if not gate.acquire(blocking=False):return None
        try:return lab.score_many(texts)
        finally:gate.release()
    def json_body():
        if not request.is_json:raise ValueError("Send application/json.")
        body=request.get_json()
        if not isinstance(body,dict):raise ValueError("Send a JSON object.")
        return body
    def preset(code):
        if not isinstance(code,str) or code not in examples:raise ValueError("Select a known fictional example.")
        return examples[code]["text"]
    def hosted_batch(body):
        if set(body)!={"samples"}:raise ValueError("Select fictional example IDs only.")
        codes=body["samples"]
        if not isinstance(codes,list) or not 1<=len(codes)<=12:raise ValueError("Select 1–12 fictional examples.")
        texts=[preset(c) for c in codes]
        if len(set(codes))!=len(codes):raise ValueError("Select distinct examples.")
        return texts
    def export_results(results):
        output=io.StringIO(newline="")
        writer=csv.writer(output);writer.writerow(["row","decision","weighted_vote","review_recommended","indicators"])
        for i,r in enumerate(results):writer.writerow([i+1,r["decision"],round(r["score"],6),str(r["review_recommended"]).lower(),"|".join(x["code"] for x in r["indicators"])])
        return Response(output.getvalue(),mimetype="text/csv",headers={"Content-Disposition":"attachment; filename=spam-review-results.csv"})
    @app.post("/predict")
    def predict():
        body=json_body()
        if hosted:
            if set(body)!={"sample"}:raise ValueError("Select a fictional example ID only.")
            text=preset(body["sample"])
        else:text=validate_text(body.get("text"))
        results=run([text])
        if results is None:return jsonify(error="Busy; retry shortly."),503
        return jsonify(results[0])
    @app.post("/predict/batch")
    def batch():
        body=json_body()
        if hosted:texts=hosted_batch(body)
        else:
            texts=body.get("texts")
            if not isinstance(texts,list) or not 1<=len(texts)<=MAX_BATCH:raise ValueError(f"Send 1–{MAX_BATCH} messages.")
            texts=[validate_text(t) for t in texts]
        results=run(texts)
        if results is None:return jsonify(error="Busy; retry shortly."),503
        return jsonify(results=[{"row":i+1,**r} for i,r in enumerate(results)])
    @app.post("/predict/export")
    def predict_export():
        if not hosted:abort(404)
        results=run(hosted_batch(json_body()))
        if results is None:return jsonify(error="Busy; retry shortly."),503
        return export_results(results)
    @app.post("/predict/csv")
    def predict_csv():
        if hosted:abort(403)
        upload=request.files.get("file")
        if upload is None:raise ValueError("Upload CSV with a text column.")
        try:
            raw=upload.stream.read(MAX_UPLOAD+1)
            if len(raw)>MAX_UPLOAD:raise ValueError("CSV exceeds upload limit.")
            reader=csv.DictReader(io.StringIO(raw.decode("utf-8-sig"),newline=""),strict=True)
            if not reader.fieldnames or reader.fieldnames.count("text")!=1:raise ValueError("CSV requires exactly one text column.")
            texts=[]
            for row in reader:
                if len(texts)>=MAX_BATCH:raise ValueError(f"Maximum {MAX_BATCH} CSV messages.")
                if None in row or any(v is None for v in row.values()):raise ValueError("CSV rows must match the header.")
                texts.append(validate_text(row.get("text")))
        except (UnicodeError,csv.Error):raise ValueError("Invalid UTF-8 CSV.")
        if not texts:raise ValueError("CSV contains no messages.")
        results=run(texts)
        if results is None:return jsonify(error="Busy; retry shortly."),503
        # Never echo input or other uploaded columns. All output values are generated;
        # spreadsheet formulas in user-provided text cannot flow to the CSV output.
        return export_results(results)
    @app.get("/dataset/sample")
    def sample():
        if not lab.synthetic:return jsonify(error="Only the fictional fixture may be sampled."),403
        n=request.args.get("n",default=6,type=int)
        n=max(1,min(n,12))
        # Deterministic held-out synthetic examples; never sample training rows.
        picks=[lab.records[i] for i in lab.test_idx[:n]]
        scored=run([r.text for r in picks])
        if scored is None:return jsonify(error="Busy; retry shortly."),503
        return jsonify(source="fictional held-out test rows",n=n,results=[{"text":r.text,"label":"spam" if r.label else "ham","pred_spam":s["is_spam"],"score":s["score"],"correct":s["is_spam"]==bool(r.label)} for r,s in zip(picks,scored)])
    return app

def create_hosted_app():
    return create_app(hosted=True,public_origin=os.environ["SPAM_PUBLIC_ORIGIN"])

if __name__=="__main__":
    create_app().run(host="127.0.0.1",port=5000,debug=False,threaded=True)
