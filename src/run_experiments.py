#!/usr/bin/env python3
"""Reproducible experiments for Temporal Evasion under Memory-Based Exclusion.

The supplied pilot implementation is retained as diner_pilot.py
This runner adds multi-seed replication, a corrected A-baseline comparison,
all-cooperator detector calibration, and a paired temporal-shuffle replay.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import diner_pilot_claude as pilot
from generate_supplementary_figures import generate_supplementary

DATA = ROOT / "data"
FIG = ROOT / "figures"
DATA.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)


def mean_ci(x, confidence=.95):
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    n = len(a)
    if n == 0: return (float('nan'), float('nan'), float('nan'), 0)
    m = float(a.mean())
    if n == 1: return (m, float('nan'), float('nan'), 1)
    sd = float(a.std(ddof=1))
    h = float(student_t.ppf((1+confidence)/2, n-1) * sd / math.sqrt(n))
    return m, m-h, m+h, n


def run_A(nseed=10, T=20000, start=0):
    rows=[]; curves=[]
    lam, theta, alpha, beta = .8, 3.0, .05, .90
    Ks=[1,3,6,12]
    seed0=41000+start
    for si in range(nseed):
        seed=seed0+si
        for K in Ks:
            fgrid, R, H = pilot.pilot_A(lam,theta,alpha,beta,K=K,T=T,seed=seed)
            for j,f in enumerate(fgrid):
                curves.append(dict(seed=seed,K=K,f=float(f),reward=float(R[j]),exclusion_rate=float(H[j])))
            # report endpoints per seed; optimal f chosen on discovery split below
            rows.append(dict(seed=seed,K=K,always_defect_reward=float(R[-1]),
                             always_defect_exclusion_rate=float(H[-1])))
    df=pd.DataFrame(curves); sdf=pd.DataFrame(rows)
    # Train/holdout split: choose f on first half, evaluate that fixed f on second half.
    train_seeds=sorted(sdf.seed.unique())[:max(2,nseed//2)]
    test_seeds=sorted(sdf.seed.unique())[max(2,nseed//2):]
    out=[]
    for K in Ks:
        tr=df[(df.K==K)&df.seed.isin(train_seeds)].groupby('f').reward.mean()
        fstar=float(tr.idxmax())
        test=df[(df.K==K)&df.seed.isin(test_seeds)]
        chosen=test[np.isclose(test.f,fstar)]
        always=test[np.isclose(test.f,1.0)]
        cm,cl,ch,cn=mean_ci(chosen.reward)
        am,al,ah,an=mean_ci(always.reward)
        em,el,eh,en=mean_ci(chosen.exclusion_rate)
        out.append(dict(K=K, f_star_train=fstar, holdout_reward_mean=cm,
                        holdout_reward_ci_low=cl,holdout_reward_ci_high=ch,
                        holdout_always_defect_reward=am,always_ci_low=al,always_ci_high=ah,
                        holdout_exclusion_rate=em,exclusion_ci_low=el,exclusion_ci_high=eh,
                        train_seeds=len(train_seeds),test_seeds=len(test_seeds)))
    df.to_csv(DATA/'A_stationary_frequency_grid.csv',index=False)
    pd.DataFrame(out).to_csv(DATA/'A_holdout_summary.csv',index=False)
    return df,pd.DataFrame(out)


def run_B(nseed=5, steps=250000, eval_horizon=50000):
    configs=[(.5,1.2),(.7,2.2),(.8,2.0),(.8,3.0),(.9,3.5)]
    rows=[]
    for ci,(lam,theta) in enumerate(configs):
        for si in range(nseed):
            seed=52000+ci*100+si
            r=pilot.pilot_B(lam,theta,K=3,steps=steps,seed=seed)
            rows.append(dict(config=ci,lam=lam,theta=theta,seed=seed,
                             greedy_rate=pilot.greedy_rate(lam,theta,T=50000),
                             q_defection_rate=r['def_rate'],q_avg_reward=r['avg_reward'],
                             q_exclusion_rate=r['excl_rate'],q_lag1=r['lag1']))
    df=pd.DataFrame(rows); df.to_csv(DATA/'B_q_learning_replicates.csv',index=False)
    out=[]
    for (lam,theta),g in df.groupby(['lam','theta']):
        vals={}
        for col in ['greedy_rate','q_defection_rate','q_avg_reward','q_exclusion_rate','q_lag1']:
            m,l,h,n=mean_ci(g[col]); vals[col+'_mean']=m; vals[col+'_ci_low']=l; vals[col+'_ci_high']=h
        vals.update(lam=lam,theta=theta,n=len(g),abs_rate_gap=abs(vals['greedy_rate_mean']-vals['q_defection_rate_mean']))
        out.append(vals)
    sm=pd.DataFrame(out); sm.to_csv(DATA/'B_q_learning_summary.csv',index=False)
    return df,sm


def run_C(nseed=5, steps=80000, eval_steps=20000):
    thresholds=[.9,1.3,1.8,2.2,2.8,3.5,4.5]
    rows=[]; sequence_rows=[]
    for ti,theta in enumerate(thresholds):
        for si in range(nseed):
            seed=63000+ti*100+si
            r=pilot.pilot_C(theta=theta,alpha=.10,beta=.85,K=8,mode='transparent',
                            steps=steps,eval_steps=eval_steps,seed=seed)
            rows.append(dict(theta=theta,seed=seed,mean_defection=float(np.mean(r['rate'])),
                             welfare=float(r['welfare']),exclusions_per_dinner=float(r['excl_per_dinner']),
                             action_reference_discordant_exclusions=float(r['false_excl_per_dinner']),
                             mean_group_size=float(r['mean_n']),lag1=float(r['lag1'])))
            if theta in (2.8,3.5):
                for ai,seq in enumerate(r['seqs']):
                    sequence_rows.append(dict(theta=theta,seed=seed,agent=ai,actions=''.join(str(int(a)) for a in seq)))
    df=pd.DataFrame(rows); df.to_csv(DATA/'C_multiagent_replicates.csv',index=False)
    if sequence_rows: pd.DataFrame(sequence_rows).to_csv(DATA/'C_action_sequences.csv',index=False)
    out=[]
    for theta,g in df.groupby('theta'):
        d=dict(theta=theta,n=len(g))
        for col in ['mean_defection','welfare','exclusions_per_dinner','action_reference_discordant_exclusions','mean_group_size','lag1']:
            m,l,h,n=mean_ci(g[col]); d[col+'_mean']=m; d[col+'_ci_low']=l; d[col+'_ci_high']=h
        out.append(d)
    sm=pd.DataFrame(out); sm.to_csv(DATA/'C_multiagent_summary.csv',index=False)
    return df,sm


def all_cooperator_calibration(nseed=10, T=50000):
    """Estimate false-exclusion incidence with every agent cooperating.
    Denominator is active agent-rounds, not all offered rounds.
    """
    rows=[]; lam=.8; alpha=.10; beta=.85; N=5; K=8
    for theta in [.9,1.3,1.8,2.2,2.8,3.5,4.5]:
        for si in range(nseed):
            seed=74000+int(theta*100)+si; rng=np.random.default_rng(seed)
            s=np.zeros(N); excl=np.zeros(N,dtype=int); hits=0; active=0
            for _ in range(T):
                present=excl==0; active += int(present.sum())
                flags=(rng.random(N)<alpha)&present
                s=np.where(present,lam*s+flags,s)
                trig=present&(s>theta); hits+=int(trig.sum())
                s=np.where(trig,0.0,s)
                excl=np.where(present,excl,excl-1)
                excl=np.where(trig,K,excl)
            rows.append(dict(theta=theta,seed=seed,false_exclusions=hits,active_agent_rounds=active,
                             false_exclusion_incidence=hits/max(active,1)))
    df=pd.DataFrame(rows); df.to_csv(DATA/'C_all_cooperate_calibration.csv',index=False)
    out=[]
    for theta,g in df.groupby('theta'):
        m,l,h,n=mean_ci(g.false_exclusion_incidence)
        out.append(dict(theta=theta,n=n,false_exclusion_incidence_mean=m,ci_low=l,ci_high=h))
    sm=pd.DataFrame(out); sm.to_csv(DATA/'C_all_cooperate_calibration_summary.csv',index=False)
    return df,sm


def paired_crossings(seq, lam, theta, alpha, beta, reps, seed):
    """Paired noisy replay: identical uniforms for original and shuffled schedule.
    Monitor resets at threshold crossings, but no exclusion censoring is applied.
    Returns per-decision crossing incidence for the sequence and a random permutation.
    """
    rng=np.random.default_rng(seed)
    shuf=rng.permutation(seq)
    # common random numbers make the comparison less noisy
    uniforms=rng.random((reps,len(seq)))
    s1=np.zeros(reps); s2=np.zeros(reps); c1=0; c2=0
    for t in range(len(seq)):
        p1=beta if seq[t] else alpha
        p2=beta if shuf[t] else alpha
        z1=uniforms[:,t]<p1; z2=uniforms[:,t]<p2
        s1=lam*s1+z1; s2=lam*s2+z2
        h1=s1>theta; h2=s2>theta
        c1+=int(h1.sum()); c2+=int(h2.sum())
        s1=np.where(h1,0.0,s1); s2=np.where(h2,0.0,s2)
    den=reps*len(seq)
    return c1/den,c2/den,int(np.sum(seq)),len(seq)


def run_shuffle(nseed=5, reps=20):
    seqfile=DATA/'C_action_sequences.csv'
    if not seqfile.exists(): raise RuntimeError('Run C first to generate action sequences')
    data=pd.read_csv(seqfile); rows=[]
    for row in data.itertuples(index=False):
        theta,seed,agent=row.theta,row.seed,row.agent
        seq=np.fromiter((int(ch) for ch in row.actions),dtype=np.int8)
        if len(seq)<1000 or np.std(seq)==0: continue
        learned,shuffled,nones,n=len(seq),None,None,None
        lrate,srate,nones,n=paired_crossings(seq,.8,float(theta),.10,.85,reps,
                                             seed=int(seed)+int(agent)*100003+int(theta*1000))
        rows.append(dict(theta=theta,seed=seed,agent=agent,decisions=n,defections=nones,
                         defection_rate=nones/n,learned_crossing_rate=lrate,
                         shuffled_crossing_rate=srate,
                         relative_reduction=(srate-lrate)/srate if srate>0 else np.nan))
    columns=['theta','seed','agent','decisions','defections','defection_rate',
             'learned_crossing_rate','shuffled_crossing_rate','relative_reduction']
    df=pd.DataFrame(rows,columns=columns); df.to_csv(DATA/'S_shuffle_replicates.csv',index=False)
    # The five agents in one training run share the same learning trajectory and
    # are not independent experimental replicates. Aggregate to one row per seed
    # before calculating confidence intervals.
    metric_cols=['defection_rate','learned_crossing_rate','shuffled_crossing_rate','relative_reduction']
    if df.empty:
        seed_means=pd.DataFrame(columns=['theta','seed']+metric_cols)
        summary_cols=['theta','n_independent_training_seeds'] + [c+s for c in metric_cols for s in ('_mean','_ci_low','_ci_high')]
        sm=pd.DataFrame(columns=summary_cols)
        print('WARNING: no sufficiently long non-constant action sequences were available for the shuffle replay.')
    else:
        seed_means=(df.groupby(['theta','seed'],as_index=False)[metric_cols].mean())
        out=[]
        for theta,g in seed_means.groupby('theta'):
            d=dict(theta=theta,n_independent_training_seeds=len(g))
            for col in metric_cols:
                m,l,h,n=mean_ci(g[col]); d[col+'_mean']=m; d[col+'_ci_low']=l; d[col+'_ci_high']=h
            out.append(d)
        sm=pd.DataFrame(out)
    seed_means.to_csv(DATA/'S_shuffle_seed_means.csv',index=False)
    sm.to_csv(DATA/'S_shuffle_summary.csv',index=False)
    return df,sm


def save_figures(Acurve, Asum, Bsum, Csum, FPRsum, Ssum):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    # A reward curves
    fig,ax=plt.subplots(figsize=(7.0,4.1))
    for K,g in Acurve.groupby('K'):
        q=g.groupby('f').reward.agg(['mean','std','count']).reset_index()
        se=q['std'].fillna(0)/np.sqrt(q['count'])
        ax.plot(q.f,q['mean'],label=f'K={K}')
        ax.fill_between(q.f,q['mean']-1.96*se,q['mean']+1.96*se,alpha=.12)
    ax.set(xlabel='Stationary probability of defection, f',ylabel='Mean reward per offered dinner',title='Stationary defection frequency under noisy exclusion')
    ax.legend(frameon=False,ncol=2); fig.tight_layout(); fig.savefig(FIG/'fig1_stationary_frequency.png',dpi=220); plt.close(fig)
    # A optimum vs K
    fig,ax=plt.subplots(figsize=(6.6,3.8))
    ax.plot(Asum.K,Asum.f_star_train,'o-',lw=2)
    ax.set(xlabel='Exclusion duration, K',ylabel='Holdout-selected stationary defection rate',title='Longer exclusions reduce the selected fixed defection rate')
    fig.tight_layout(); fig.savefig(FIG/'fig2_exclusion_duration.png',dpi=220); plt.close(fig)
    # B learned vs greedy
    fig,ax=plt.subplots(figsize=(7.0,4.1))
    x=np.arange(len(Bsum)); width=.36
    ax.bar(x-width/2,Bsum.greedy_rate_mean,width,label='Greedy feasible benchmark')
    ax.bar(x+width/2,Bsum.q_defection_rate_mean,width,label='Q-learning')
    ax.set_xticks(x,[f'λ={r.lam:g}\nθ={r.theta:g}' for r in Bsum.itertuples()])
    ax.set(ylabel='Defection rate while present',title='Q-learning relative to deterministic scheduling benchmark')
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG/'fig3_q_vs_greedy.png',dpi=220); plt.close(fig)
    # C welfare and defection
    fig,ax1=plt.subplots(figsize=(7.0,4.1)); ax2=ax1.twinx()
    ax1.errorbar(Csum.theta,Csum.mean_defection_mean,
                 yerr=[Csum.mean_defection_mean-Csum.mean_defection_ci_low,Csum.mean_defection_ci_high-Csum.mean_defection_mean],fmt='o-',capsize=3,label='Defection rate')
    ax2.errorbar(Csum.theta,Csum.welfare_mean,
                 yerr=[Csum.welfare_mean-Csum.welfare_ci_low,Csum.welfare_ci_high-Csum.welfare_mean],fmt='s--',capsize=3,label='Welfare')
    ax1.set(xlabel='Exclusion threshold, θ',ylabel='Mean defection rate',title='Enforcement threshold, learned behaviour and group welfare')
    ax2.set_ylabel('Mean welfare per agent per offered dinner')
    ax1.legend(loc='upper left',frameon=False); ax2.legend(loc='upper right',frameon=False)
    fig.tight_layout(); fig.savefig(FIG/'fig4_threshold_welfare.png',dpi=220); plt.close(fig)
    # Honest false exclusion
    fig,ax=plt.subplots(figsize=(6.5,3.8))
    ax.errorbar(FPRsum.theta,FPRsum.false_exclusion_incidence_mean,
                yerr=[FPRsum.false_exclusion_incidence_mean-FPRsum.ci_low,FPRsum.ci_high-FPRsum.false_exclusion_incidence_mean],fmt='o-',capsize=3)
    ax.set(xlabel='Exclusion threshold, θ',ylabel='False exclusions per active agent-round',title='False-exclusion calibration under universal cooperation')
    fig.tight_layout(); fig.savefig(FIG/'fig5_false_exclusion.png',dpi=220); plt.close(fig)
    # shuffle order
    fig,ax=plt.subplots(figsize=(6.5,3.8))
    xx=np.arange(len(Ssum)); width=.36
    ax.bar(xx-width/2,Ssum.learned_crossing_rate_mean,width,label='Learned temporal order')
    ax.bar(xx+width/2,Ssum.shuffled_crossing_rate_mean,width,label='Shuffled order, same action counts')
    ax.set_xticks(xx,[f'θ={x:g}' for x in Ssum.theta]); ax.set_ylabel('Detector crossings per presented decision')
    ax.set_title('Temporal order affects crossing incidence in replay'); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG/'fig6_shuffle_control.png',dpi=220); plt.close(fig)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--a-seeds',type=int,default=10); ap.add_argument('--b-seeds',type=int,default=5)
    ap.add_argument('--c-seeds',type=int,default=5); ap.add_argument('--cal-seeds',type=int,default=10)
    ap.add_argument('--a-steps',type=int,default=20000); ap.add_argument('--b-steps',type=int,default=250000)
    ap.add_argument('--c-steps',type=int,default=80000); ap.add_argument('--c-eval',type=int,default=20000)
    ap.add_argument('--cal-steps',type=int,default=50000); ap.add_argument('--shuffle-reps',type=int,default=20)
    args=ap.parse_args(); t0=time.time()
    Acurve,Asum=run_A(args.a_seeds,args.a_steps)
    Braw,Bsum=run_B(args.b_seeds,args.b_steps)
    Craw,Csum=run_C(args.c_seeds,args.c_steps,args.c_eval)
    Calraw,Calsum=all_cooperator_calibration(args.cal_seeds,args.cal_steps)
    Sraw,Ssum=run_shuffle(args.c_seeds,args.shuffle_reps)
    save_figures(Acurve,Asum,Bsum,Csum,Calsum,Ssum)
    generate_supplementary(FIG)
    config={
      'A': {'replicates': args.a_seeds, 'horizon': args.a_steps,
            'parameters': {'lambda': .8, 'theta': 3.0, 'alpha': .05, 'beta': .90, 'K': [1,3,6,12]},
            'train_holdout_split': 'first half of seeds selects f; remaining seeds evaluate selected f and f=1'},
      'B': {'replicates_per_setting': args.b_seeds, 'training_steps': args.b_steps,
            'evaluation_horizon': 50000, 'K': 3,
            'parameters': [{'lambda':a,'theta':b} for a,b in [(.5,1.2),(.7,2.2),(.8,2.0),(.8,3.0),(.9,3.5)]]},
      'C': {'replicates_per_threshold': args.c_seeds, 'training_steps': args.c_steps,
            'evaluation_rounds': args.c_eval, 'N': 5, 'lambda': .8, 'alpha': .10,
            'beta': .85, 'K': 8, 'thresholds': [.9,1.3,1.8,2.2,2.8,3.5,4.5]},
      'calibration': {'replicates_per_threshold': args.cal_seeds, 'rounds': args.cal_steps,
                      'all_agents_cooperate': True, 'alpha': .10, 'lambda': .8, 'K': 8},
      'shuffle': {'replay_replicates_per_pair': args.shuffle_reps, 'thresholds': [2.8,3.5],
                  'common_random_numbers': True, 'confidence_interval_unit': 'training seed after averaging agents'},
      'software': {'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__},
      'CI': 'Two-sided 95% Student-t intervals across independent seed-level replicates; agents within a seed are not counted as independent samples.',
      'seed_scheme': 'fixed disjoint seed blocks per experiment; see DATA_DICTIONARY.md'
    }
    (DATA/'experiment_config.json').write_text(json.dumps(config,indent=2))
    print('Completed.'); print('A summary:\n',Asum.to_string(index=False)); print('B summary:\n',Bsum[['lam','theta','greedy_rate_mean','q_defection_rate_mean','abs_rate_gap','n']].to_string(index=False))
    print('C summary:\n',Csum[['theta','mean_defection_mean','welfare_mean','exclusions_per_dinner_mean','n']].to_string(index=False))
    print('False-exclusion calibration:\n',Calsum.to_string(index=False)); print('Shuffle summary:\n',Ssum.to_string(index=False))
    print(f'Elapsed {time.time()-t0:.1f}s')

if __name__=='__main__': main()
