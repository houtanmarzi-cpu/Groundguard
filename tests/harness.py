#!/usr/bin/env python3
"""Author: Houtan Marzi (هوتن مرزی)
Copyright (c) 2026 Houtan Marzi. All Rights Reserved.
Large harness: synthetic claim grid across types/stakes/evidence, invariant checks,
calibration metrics, risk-coverage curve. Deterministic, no network.
"""
import itertools, json, sys
sys.path.insert(0, "src")
from groundguard import score, calibration
def main():
    cases=[]; violations=[]
    for ctype,stakes,s,tool,k in itertools.product(
        ["fact","number","date","citation","quote","memory","completion","tool_result","inference","identity","arithmetic","current_state"],
        ["low","medium","high","critical"],[0,0.3,0.6,0.9,1.0],[False,True],[0,0.5,0.9]):
        c={"text":"synthetic","claim_type":ctype,"stakes":stakes,"source_strength":s,"retrieval_quality":s,
            "corroboration":3 if s>0.5 else 0,"age_hours":1,"tool_evidence":tool,"contradiction":k,
            "model_confidence":0.9,"verifiability":0.8}
        r=score(c); cases.append(r)
        if k>=0.7 and r["decision"]!="refuse_to_assert": violations.append(("contradiction",c,r))
        if ctype in ("number","date","citation","quote","identity") and s==0 and not tool and r["decision"].startswith("assert"):
            violations.append(("exact_no_source",c,r))
        if not (0<=r["posterior"]<=1 and 0<=r["entropy_bits"]<=1.001): violations.append(("range",c,r))
    # monotonicity: more source strength never lowers grounding
    prev=-1
    for s in [i/20 for i in range(21)]:
        g=score({"source_strength":s,"retrieval_quality":s,"age_hours":1})["G_grounding"]
        if g<prev-1e-9: violations.append(("monotonicity",s,g))
        prev=g
    # calibration on synthetic well-calibrated pairs
    pairs=[(i/100, 1 if j < i else 0) for i in range(5,100,5) for j in range(100)]
    cal=calibration(pairs)
    decisions={}
    for r in cases: decisions[r["decision"]]=decisions.get(r["decision"],0)+1
    report={"cases":len(cases),"violations":len(violations),"decisions":decisions,"calibration_synthetic":cal,
             "assert_rate":round(decisions.get("assert",0)/len(cases),3)}
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 1 if violations else 0
if __name__=="__main__": raise SystemExit(main())
