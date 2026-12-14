#!/usr/bin/env python3
"""Author: Houtan Marzi (هوتن مرزی)
Copyright (c) 2026 Houtan Marzi. All Rights Reserved.
GROUNDGUARD v1.0 — anti-hallucination claim scoring.
Mathematical models: Bayesian log-odds updating, corroboration saturation,
exponential freshness decay, calibration gap, entropy of belief,
conformal-style selective prediction threshold, risk-coverage tradeoff.
Public layer: structural model only; private calibrated weights are not included.
"""
import argparse, json, math, sys
def clamp(x,lo=0.0,hi=1.0): return max(lo,min(hi,x))
def sigmoid(x): return 1/(1+math.exp(-max(-30,min(30,x))))
def logit(p): p=clamp(p,1e-6,1-1e-6); return math.log(p/(1-p))
TAU={"price_stock":1,"news":6,"weather":3,"schedule":24,"general_fact":8760,"personal":2160,"medical":4320,"legal":4320,"code_api":2160,"default":720}
TYPE={"fact":1,"number":1.25,"date":1.25,"citation":1.4,"quote":1.4,"memory":1.2,"completion":1.3,"tool_result":1.4,"inference":.9,"identity":1.3,"arithmetic":1.1,"current_state":1.3}
STAKES={"low":.2,"medium":.5,"high":.85,"critical":1}
def score(c):
    s=clamp(float(c.get("source_strength",0))); q=clamp(float(c.get("retrieval_quality",0)))
    n=max(0,int(c.get("corroboration",0))); corr=1-math.exp(-n/2)
    age=c.get("age_hours"); tau=float(c.get("tau_hours") or TAU.get(c.get("domain","default"),720))
    f=clamp(float(c["freshness"])) if c.get("freshness") is not None else (0.5 if age is None else math.exp(-max(0,float(age))/tau))
    tool=1.0 if c.get("tool_evidence") else 0.0; k=clamp(float(c.get("contradiction",0)))
    m=clamp(float(c.get("model_confidence",.5))); v=clamp(float(c.get("verifiability",.5)))
    stakes=STAKES[c["stakes"]] if isinstance(c.get("stakes"),str) else clamp(float(c.get("stakes",.5)))
    ctype=c.get("claim_type","fact"); tf=TYPE.get(ctype,1)
    # Bayesian log-odds: prior from model confidence (discounted), evidence likelihood ratios
    lo=0.5*logit(m) + 2.2*s + 1.2*q + 1.0*corr + 0.8*f*s + 1.5*tool - 3.0*k - 0.8
    posterior=sigmoid(lo)
    G=clamp(0.35*s+0.20*q+0.15*corr+0.15*f*s+0.15*tool-0.35*k)
    # belief entropy (bits), max at posterior .5
    p=clamp(posterior,1e-9,1-1e-9); entropy=-(p*math.log2(p)+(1-p)*math.log2(1-p))
    gap=max(0.0,m-G); H=clamp(0.75*(1-G)+0.25*gap+0.30*k); R=clamp(stakes*(1-G)*tf)
    # conformal-style selective threshold rises with stakes
    alpha=0.05 if stakes>=0.8 else 0.10
    threshold=1-alpha*(0.5 if stakes>=0.8 else 1.0)  # illustrative public threshold
    exact=any(c.get(x) for x in ("is_number","is_date","is_name")) or ctype in ("number","date","citation","quote","identity")
    if k>=0.7: decision,action="refuse_to_assert","Contradictory evidence: surface conflict, do not assert."
    elif G>=(0.85 if stakes>=0.8 else 0.80) and H<=0.25 and posterior>=0.75: decision,action="assert","Assert plainly; cite source."
    elif G>=(0.70 if stakes>=0.8 else 0.60) and H<=0.45: decision,action="assert_with_hedge_and_source","Assert with attribution and calibrated hedge."
    elif v>=0.5: decision,action="verify_first","Verify via tool/file/web, then re-score."
    elif stakes>=0.8 and G<0.4: decision,action="refuse_to_assert","High stakes, weak grounding: refuse."
    else: decision,action="say_unknown","Say unknown plainly."
    if exact and s==0 and not tool and decision.startswith("assert"):
        decision,action="verify_first","Exact value with no source: never assert from memory."
    return {"claim":c.get("text",""),"claim_type":ctype,"G_grounding":round(G,3),"posterior":round(posterior,3),
      "entropy_bits":round(entropy,3),"R_risk":round(R,3),"H_hallucination_proxy":round(H,3),
      "freshness":round(f,3),"corroboration_saturation":round(corr,3),"calibration_gap":round(gap,3),
      "selective_threshold":round(threshold,3),"stakes":stakes,"decision":decision,"required_action":action}
def calibration(pairs):
    """pairs: [(predicted_prob, outcome 0/1)] -> Brier score + ECE (10 bins)."""
    if not pairs: return {"brier":None,"ece":None,"n":0}
    brier=sum((p-y)**2 for p,y in pairs)/len(pairs); ece=0.0
    for i in range(10):
        bucket=[(p,y) for p,y in pairs if i/10<=p<(i+1)/10 or (i==9 and p==1)]
        if bucket: ece+=len(bucket)/len(pairs)*abs(sum(p for p,_ in bucket)/len(bucket)-sum(y for _,y in bucket)/len(bucket))
    return {"brier":round(brier,4),"ece":round(ece,4),"n":len(pairs)}
def main():
    ap=argparse.ArgumentParser(description="GROUNDGUARD v1.0"); sub=ap.add_subparsers(dest="cmd",required=True)
    for name in ("score","batch"):
        sp=sub.add_parser(name); sp.add_argument("--json"); sp.add_argument("--file")
    a=ap.parse_args(); raw=a.json or (open(a.file).read() if a.file else sys.stdin.read()); data=json.loads(raw)
    print(json.dumps([score(c) for c in data] if a.cmd=="batch" else score(data),ensure_ascii=False,indent=2))
if __name__=="__main__": main()
