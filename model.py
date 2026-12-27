"""Five-model weighted voting lab. Fit train only, weight validation only, report test once."""
from __future__ import annotations
import re
import unicodedata
from dataclasses import dataclass
from collections import Counter
from urllib.parse import urlsplit
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,average_precision_score
from xgboost import XGBClassifier
from dataset import Record,synthetic_records,challenge_records,validate_text,deduplicate

SEED=42
URL_RE=re.compile(r'(?i)\bhttps?://[^\s<>"\']{1,2048}')
MAIL_RE=re.compile(r'(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b')
MODELS=("naive_bayes","random_forest","svm","logistic_regression","xgb")
def normalize(text:str)->str:
    text=unicodedata.normalize('NFKC',text).casefold()
    text=URL_RE.sub(' urltoken ',text)
    text=MAIL_RE.sub(' emailtoken ',text)
    return " ".join(re.sub(r'\d+',' numtoken ',text).split())

def phishing_indicators(text:str)->list[dict]:
    """Independent lexical review cues, never fetch links or claim verified phishing."""
    t=unicodedata.normalize('NFKC',text).casefold()
    flags=[]
    def add(code,title,explain):
        flags.append({"code":code,"title":title,"description":explain})
    urls=URL_RE.findall(t)
    if urls:add("link","URL present","Inspect the destination independently; no network lookup was performed.")
    if re.search(r'\b(urgent|urgently|immediately|act now|within an hour|final notice|before expiry|expires in minutes|suspend(?:ed)?|cancelled)\b',t):
        add("urgency","Time pressure","Urgency or threatened account restrictions may merit review.")
    if re.search(r'\b(verify|confirm|enter|share|send|reply with|provide|submit|request)\b.{0,80}\b(password|pin|otp|one.time code|verification code|recovery code|credentials|login details|card details|billing details)\b',t):
        add("credentials","Credential-related language","A request-like phrase appears near a sensitive credential term; context matters.")
    if re.search(r'\b(transfer (?:money|funds|cash)|pay (?:a|an|through)|upfront fee|processing fee|gift cards|advance release fee|new account|new payment address)\b',t):
        add("payment","Payment-related language","An unusual payment or financial request may require independent verification.")
    if re.search(r'\b(confidential request|do not contact|keep (?:the request|this) confidential|bypass the normal approval|account alert|selected for|unusual activity)\b',t):
        add("context","Social-engineering cue","Language associated with authority, secrecy or unsolicited selection was found.")
    if any(_link_shape(url) for url in urls):add("link_shape","Unusual URL structure","A URL uses a numeric host or embedded user information; review without opening it.")
    return flags

def _link_shape(url:str)->bool:
    try:
        from ipaddress import ip_address
        u=urlsplit(url)
        if u.username is not None:return True
        ip_address(u.hostname or "")
        return True
    except (ValueError,TypeError):return False

def group_split(records:list[Record])->tuple[np.ndarray,np.ndarray,np.ndarray]:
    groups=np.array([r.group for r in records]);y=np.array([r.label for r in records]);idx=np.arange(len(records))
    if len(set(groups))<10 or set(y)!={0,1}:raise ValueError("Need both labels and at least ten distinct groups.")
    best=None
    for tr,remaining in GroupShuffleSplit(n_splits=32,test_size=.4,random_state=SEED).split(idx,y,groups):
        for va0,te0 in GroupShuffleSplit(n_splits=8,test_size=.5,random_state=SEED+1).split(remaining,y[remaining],groups[remaining]):
            va,te=remaining[va0],remaining[te0]
            if any(len(set(y[x]))!=2 for x in (tr,va,te)):continue
            score=sum(abs(len(x)/len(y)-p)+abs(float(y[x].mean())-float(y.mean())) for x,p in [(tr,.6),(va,.2),(te,.2)])
            if best is None or score<best[0]:best=(score,tr,va,te)
    if best is None:raise ValueError("Unable to create train, validation and test groups containing both classes.")
    _,tr,va,te=best
    assert not(set(groups[tr])&set(groups[va]) or set(groups[tr])&set(groups[te]) or set(groups[va])&set(groups[te]))
    return tr,va,te

def metrics(y,pred,score=None):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    out={"accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),"n":len(y)}
    if score is not None:out["average_precision"]=float(average_precision_score(y,score))
    return out

class SpamLab:
    def __init__(self,records=None,source="fictional message families (synthetic)"):
        self.records,dropped=deduplicate(synthetic_records() if records is None else records)
        self.source=source;self.synthetic=records is None
        self.train_idx,self.val_idx,self.test_idx=group_split(self.records)
        tr,va,te=self.train_idx,self.val_idx,self.test_idx
        texts=[normalize(r.text) for r in self.records];y=np.array([r.label for r in self.records])
        self.vectorizer=FeatureUnion([
            ("word",TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True,max_features=12000)),
            ("char",TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,sublinear_tf=True,max_features=12000))
        ])
        classifier_list=[
            ComplementNB(alpha=.5),
            RandomForestClassifier(n_estimators=80,random_state=SEED,n_jobs=1,class_weight="balanced_subsample",min_samples_leaf=2),
            LinearSVC(C=1,random_state=SEED,class_weight='balanced'),
            LogisticRegression(C=2,max_iter=500,random_state=SEED,class_weight='balanced'),
            XGBClassifier(n_estimators=65,max_depth=3,learning_rate=.12,random_state=SEED,n_jobs=1,tree_method='hist',eval_metric='logloss')
        ]
        with threadpool_limits(limits=1):
            # Vocabulary and IDF learned only on train. Validation is never fit on.
            train_x=self.vectorizer.fit_transform([texts[i] for i in tr])
            val_x=self.vectorizer.transform([texts[i] for i in va])
            test_x=self.vectorizer.transform([texts[i] for i in te])
            self.models=dict(zip(MODELS,classifier_list))
            val_metrics={};test_metrics={};test_votes=[]
            for name,clf in self.models.items():
                clf.fit(train_x,y[tr])
                vp=clf.predict(val_x)
                val_metrics[name]=float(balanced_accuracy_score(y[va],vp))
                tp=clf.predict(test_x)
                test_metrics[name]=metrics(y[te],tp)
                test_votes.append(tp)
        raw=np.array(list(val_metrics.values()));self.weights=raw/raw.sum() if raw.sum()>0 else np.ones(len(MODELS))/len(MODELS)
        self.threshold=.5
        score=np.clip(self.weights@np.vstack(test_votes),0,1)
        self.report={
            "source":source,"synthetic":self.synthetic,"seed":SEED,"split_strategy":"group-disjoint 60/20/20 target; labels in each partition",
            "weight_basis":"validation balanced accuracy, normalized; test never used to set weights",
            "score_type":"weighted_vote","threshold":self.threshold,"rows":len(self.records),"duplicates_removed":dropped,
            "splits":{name:{"rows":len(ix),"groups":len({self.records[i].group for i in ix}),"ham":int((y[ix]==0).sum()),"spam":int((y[ix]==1).sum())} for name,ix in [('train',tr),('validation',va),('test',te)]},
            "models":{name:{**test_metrics[name],"validation_balanced_accuracy":val_metrics[name],"weight":float(self.weights[i])} for i,name in enumerate(MODELS)},
            "ensemble":metrics(y[te],score>self.threshold,score),
            "n":len(te)
        }
        if self.synthetic:
            challenge=challenge_records()
            results=self.score_many([r.text for r in challenge])
            self.report["challenge"]={**metrics([r.label for r in challenge],[int(v["is_spam"]) for v in results],[v["score"] for v in results]),"source":"separate off-template fictional examples"}
    def score_many(self,texts:list[str])->list[dict]:
        texts=[validate_text(t) for t in texts]
        if not texts:return []
        vec=self.vectorizer.transform([normalize(t) for t in texts])
        # One prediction batch per classifier, not repeated inference per request.
        with threadpool_limits(limits=1):
            votes=np.vstack([self.models[name].predict(vec) for name in MODELS])
        totals=np.clip(self.weights@votes,0,1)
        results=[]
        for i,t in enumerate(texts):
            f=phishing_indicators(t);codes={x['code'] for x in f};score=float(totals[i]);is_spam=bool(score>self.threshold)
            review=bool("credentials" in codes or ("payment" in codes and ("urgency" in codes or "context" in codes)) or "link_shape" in codes)
            results.append({"is_spam":is_spam,"score":score,"threshold":self.threshold,"score_type":"weighted_vote","decision":"spam" if is_spam else "ham","review_recommended":review,"indicators":f,"votes":[{"classifier":name,"vote":bool(votes[j,i]),"weight":float(self.weights[j])} for j,name in enumerate(MODELS)]})
        return results
    def score(self,text:str)->dict:return self.score_many([text])[0]
