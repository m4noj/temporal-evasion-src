#!/usr/bin/env python3
"""Generate the model architecture schematic and deterministic greedy timeline."""
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analytic_result import greedy_schedule


def architecture(path: Path):
    fig, ax = plt.subplots(figsize=(12.0, 5.7))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
    boxes = [
        (0.35, 3.75, 2.35, 1.35, "Independent Q-learners", "Choose low / high consumption"),
        (3.10, 3.75, 2.05, 1.35, "Shared cost pool", "Equal bill division"),
        (5.55, 3.75, 2.05, 1.35, "Noisy flags", "Hit rate β; false alarm α"),
        (8.00, 3.75, 3.40, 1.35, "Leaky memory", "s ← λs + z; compare with θ"),
        (8.00, 1.05, 3.40, 1.35, "Temporary exclusion", "K rounds; suspicion reset"),
        (3.10, 1.05, 3.40, 1.35, "Reward and learning", "Update Q(s,a); policies adapt"),
    ]
    for x,y,w,h,title,subtitle in boxes:
        patch=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.04,rounding_size=0.12",
                             linewidth=1.6,edgecolor="#263B50",facecolor="#EDF3F8")
        ax.add_patch(patch)
        ax.text(x+w/2,y+h*.64,title,ha="center",va="center",fontsize=11.5,fontweight="bold",color="#1D2E40")
        ax.text(x+w/2,y+h*.30,subtitle,ha="center",va="center",fontsize=9.5,color="#3F566D")
    arrows=[((2.70,4.42),(3.10,4.42)),((5.15,4.42),(5.55,4.42)),((7.60,4.42),(8.00,4.42)),
            ((9.70,3.75),(9.70,2.40)),((8.00,1.72),(6.50,1.72)),((3.10,1.72),(1.55,3.75))]
    for a,b in arrows:
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=15,linewidth=1.6,color="#49657F",
                                     connectionstyle="arc3,rad=0.0" if a[0] != 3.10 else "arc3,rad=-0.22"))
    ax.text(6,0.35,"Each agent has an individual detector; exclusion is automatic, not a group vote.",
            ha="center",fontsize=10,color="#3F566D")
    ax.set_title("Repeated cost-sharing game with individual memory-based enforcement",fontsize=15,fontweight="bold",pad=12)
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def greedy_timeline(path: Path, lam=.8, theta=2.0, horizon=50):
    actions, states = greedy_schedule(lam, theta, horizon)
    x=range(1,horizon+1)
    fig,ax=plt.subplots(figsize=(7.0,3.9))
    ax.plot(x,states,marker="o",markersize=3.2,label="Suspicion after action")
    d=[t for t,a in zip(x,actions) if a==1]
    c=[t for t,a in zip(x,actions) if a==0]
    ax.scatter(d,[states[t-1] for t in d],marker="o",s=24,label="Defection action")
    ax.scatter(c,[states[t-1] for t in c],marker="x",s=24,label="Cooperation / wait")
    ax.axhline(theta,color="black",linestyle="--",linewidth=1.2,label="Exclusion threshold")
    ax.set(xlabel="Decision period",ylabel="Leaky suspicion score",title=f"Greedy feasible schedule (λ = {lam}, θ = {theta})")
    ax.legend(frameon=False,ncol=2,fontsize=8,loc="lower right")
    fig.tight_layout();fig.savefig(path,dpi=220);plt.close(fig)


def generate_supplementary(outdir: Path = FIG):
    outdir.mkdir(parents=True,exist_ok=True)
    architecture(outdir/"fig0_model_architecture.png")
    greedy_timeline(outdir/"fig7_greedy_timeline.png")

if __name__ == "__main__":
    generate_supplementary()
    print(f"Wrote supplementary figures to {FIG}")
