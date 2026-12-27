"""Reproducible local evaluation; no serialized models or raw prediction dumps."""
import argparse
import json
from pathlib import Path
from dataset import load_csv
from model import SpamLab

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path,help="Optional locally authorized label,text[,group] CSV")
    parser.add_argument("--out",type=Path,help="Optional aggregate JSON output; no message content or keys")
    args=parser.parse_args()
    if args.csv:
        rows,source=load_csv(args.csv);lab=SpamLab(rows,source)
    else:lab=SpamLab()
    report=json.dumps(lab.report,indent=2)
    print(report)
    if args.out:args.out.write_text(report+"\n",encoding="utf-8")
if __name__=="__main__":main()
