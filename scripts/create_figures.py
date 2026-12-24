"""Create research figures from the reported experiment CSV and history files.
Usage: python scripts/create_figures.py results --output figures
Alternatively pass the extracted directory. Outputs PNG files in the current directory.
"""
import argparse
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

parser = argparse.ArgumentParser()
parser.add_argument("results", type=Path)
parser.add_argument("--output", type=Path, default=Path("."))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
source = ZipFile(args.results) if args.results.is_file() else None

def read(name):
    return pd.read_csv(source.open(name) if source else args.results / name)

r = read("experiment_results.csv").set_index("experiment")
full = [r.loc["E2_Full_10"], r.loc["E1_Full_100"]]
lora = [r.loc["E4_LoRA_10"], r.loc["E3_LoRA_100"]]
colors = ["#52667D", "#12856E"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.labelsize": 11,
    "text.color": "#203044", "axes.labelcolor": "#203044",
    "xtick.color": "#46576A", "ytick.color": "#46576A",
    "axes.edgecolor": "#D0D9E2", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
})

def save(fig, name):
    fig.savefig(args.output / name, dpi=300, bbox_inches="tight", pad_inches=.20)
    plt.close(fig)

def setup(ax):
    ax.grid(axis="y", color="#E6EBEF", linewidth=.8)
    ax.set_axisbelow(True)

def subtitle(fig, main, detail):
    fig.suptitle(main, fontsize=19, fontweight="bold", x=.07, ha="left", y=.985)
    fig.text(.07, .895, detail, fontsize=10, color="#52667D", ha="left")

x = np.arange(2)
fig, ax = plt.subplots(figsize=(8.0, 5.2))
subtitle(fig, "Classification performance by training data", "Test Macro-F1 · MARBERT on ArSAS · one run per configuration")
for k,group in enumerate([full,lora]):
    values=[100*t.test_macro_f1 for t in group]
    bars=ax.bar(x+(-.19 if k==0 else .19),values,.34,color=colors[k],label=["Full fine-tuning","LoRA (rank 8)"][k])
    ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values],padding=5,fontsize=11,fontweight="bold")
ax.set_xticks(x,["10% · 1,475 examples","100% · 14,752 examples"])
ax.set_ylabel("Test Macro-F1 (%)")
ax.set_ylim(0,100)
ax.yaxis.set_major_locator(MultipleLocator(20))
setup(ax)
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,frameon=False)
fig.subplots_adjust(top=.78,bottom=.20,left=.12,right=.97)
save(fig,"01_test_macro_f1.png")

fig, axs=plt.subplots(1,3,figsize=(12.3,5.2),gridspec_kw={"width_ratios":[1,1.22,1.22]})
subtitle(fig,"Computational efficiency of LoRA","Same Tesla T4 GPU · two epochs · timing includes validation and checkpoint saving")
ax=axs[0]
v=[r.loc["E1_Full_100","trainable_parameters"],r.loc["E3_LoRA_100","trainable_parameters"]]
bars=ax.bar([0,1],v,color=colors,width=.60)
ax.set_yscale("log");ax.set_ylim(1e5,5e8)
ax.set_xticks([0,1],["Full","LoRA"])
ax.set_title("Trainable parameters",fontweight="bold")
ax.set_ylabel("Parameters (log scale)")
ax.bar_label(bars,labels=["162.84M","297.22k"],padding=5,fontsize=10,fontweight="bold")
setup(ax)
for ax,metric,title,unit,fmt,upper in [
    (axs[1],"training_time_seconds","Training time","Seconds",".1f",490),
    (axs[2],"peak_gpu_memory_gib","Peak allocated GPU memory","GiB",".2f",3.85)]:
    for k,group in enumerate([full,lora]):
        values=[float(t[metric]) for t in group]
        bars=ax.bar(x+(-.19 if k==0 else .19),values,.34,color=colors[k],label=["Full fine-tuning","LoRA (rank 8)"][k])
        ax.bar_label(bars,labels=[format(v,fmt) for v in values],padding=4,fontsize=10,fontweight="bold")
    ax.set_xticks(x,["10%","100%"])
    ax.set_title(title,fontweight="bold",fontsize=12)
    ax.set_ylabel(unit); ax.set_ylim(0,upper); setup(ax)
handles,labels=axs[1].get_legend_handles_labels()
fig.legend(handles,labels,loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,.015))
fig.subplots_adjust(top=.77,bottom=.17,left=.08,right=.98,wspace=.43)
save(fig,"02_computational_efficiency.png")

fig,axs=plt.subplots(2,2,figsize=(8.6,6.7),sharex=True,sharey=True)
subtitle(fig,"Training and validation loss","Epoch-level history · best checkpoint chosen by validation Macro-F1 (★)")
for ax,key,label in zip(axs.flat,["E2_Full_10","E4_LoRA_10","E1_Full_100","E3_LoRA_100"],["Full · 10%","LoRA · 10%","Full · 100%","LoRA · 100%"]):
    h=read(key+"_history.csv")
    tr=h[h.loss.notna()]; va=h[h.eval_loss.notna()]
    ax.plot(tr.epoch,tr.loss,marker="o",color=colors[0],lw=2,label="Training loss")
    ax.plot(va.epoch,va.eval_loss,marker="s",color=colors[1],lw=2,label="Validation loss")
    best=va.loc[va.eval_macro_f1.idxmax()]
    ax.scatter(best.epoch,best.eval_loss,marker="*",s=190,facecolor="#EAB54F",edgecolor="#76561C",zorder=5,label="Best checkpoint")
    ax.set_title(label,fontweight="bold")
    ax.set_xticks([1,2]);ax.set_xlim(.90,2.10);ax.set_ylim(0,1.17);setup(ax)
for ax in axs[:,0]: ax.set_ylabel("Cross-entropy loss")
for ax in axs[1,:]: ax.set_xlabel("Epoch")
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,.015))
fig.subplots_adjust(top=.80,bottom=.18,left=.10,right=.98,wspace=.15,hspace=.27)
save(fig,"03_training_validation_loss.png")
if source:
    source.close()
