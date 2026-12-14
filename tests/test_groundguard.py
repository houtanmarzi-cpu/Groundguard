# Author: Houtan Marzi (هوتن مرزی)
# Copyright (c) 2026 Houtan Marzi. All Rights Reserved.
import sys; sys.path.insert(0,"src")
from groundguard import score, calibration
def test_exact_no_source():
    assert score({"claim_type":"number","model_confidence":0.99})["decision"]=="verify_first"
def test_contradiction():
    assert score({"source_strength":1,"contradiction":0.9})["decision"]=="refuse_to_assert"
def test_strong_assert():
    r=score({"source_strength":1,"retrieval_quality":1,"corroboration":5,"age_hours":0,"tool_evidence":True})
    assert r["decision"]=="assert" and r["posterior"]>0.9
def test_calibration():
    c=calibration([(0.9,1),(0.1,0)]); assert c["brier"]<0.02
