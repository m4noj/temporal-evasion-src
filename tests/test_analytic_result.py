import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from analytic_result import greedy_schedule, exhaustive_optimum

def test_greedy_matches_exhaustive_small_grid():
    for lam in [0.2,0.5,0.7,0.8,0.9]:
        for theta in [0.4,0.8,1.0,1.2,1.5,2.0,2.5,3.0]:
            for T in range(1,13):
                seq,states=greedy_schedule(lam,theta,T)
                optimum,_=exhaustive_optimum(lam,theta,T)
                assert sum(seq)==optimum
                assert max(states,default=0)<=theta+1e-12

def test_greedy_handles_infeasible_defection():
    seq,_=greedy_schedule(.8,.5,20)
    assert sum(seq)==0
