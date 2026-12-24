"""Generate E5's exploratory figure from the final experiment archive or folder.
Usage: python scripts/create_e5_figure.py results --output figures
"""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

p=argparse.ArgumentParser()
p.add_argument("results",type=Path)
p.add_argument("--output",type=Path,default=Path("."))
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
z=ZipFile(a.results) if a.results.is_file() else None
def read(name):
    return pd.read_csv(z.open(name) if z else a.results/name)

r=read("experiment_results.csv").set_index("experiment")
keys=["E2_Full_10","E4_LoRA_10","E5_LoRA_10_Extended"]
labels=["Full\n2 epochs","LoRA\n2 epochs","LoRA\n20 epochs"]
values=r.loc[keys]
h=read("E5_LoRA_10_Extended_history.csv")
tr=h[h.loss.notna()]
va=h[h.eval_loss.notna()]
best=va.loc[va.eval_macro_f1.idxmax()]
colors=["#52667D","#9CAFC1","#12856E"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
    "axes.spines.top":False,"axes.spines.right":False,
    "axes.titlesize":13,"axes.labelsize":11,"text.color":"#203044",
    "axes.labelcolor":"#203044","xtick.color":"#46576A","ytick.color":"#46576A",
    "axes.edgecolor":"#D0D9E2","figure.facecolor":"white","savefig.facecolor":"white"})
fig,axs=plt.subplots(2,2,figsize=(10.8,7.9))
fig.suptitle("Exploratory study: extending LoRA training",x=.075,ha="left",y=.98,fontsize=20,fontweight="bold")
fig.text(.075,.92,"1,475 training examples · rank 8 for LoRA · one run per configuration · Tesla T4",fontsize=11,color="#52667D")
x=np.arange(3)
ax=axs[0,0]
f=100*values.test_macro_f1.to_numpy()
bars=ax.bar(x,f,color=colors,width=.62)
ax.bar_label(bars,labels=[f"{v:.2f}%" for v in f],padding=5,fontweight="bold")
ax.set_xticks(x,labels); ax.set_ylim(0,100); ax.set_ylabel("Test Macro-F1 (%)")
ax.set_title("A. Classification performance",fontweight="bold")
ax.yaxis.set_major_locator(MultipleLocator(20))

ax=axs[0,1]
t=values.training_time_seconds.to_numpy()
bars=ax.bar(x,t,color=colors,width=.62)
ax.bar_label(bars,labels=[f"{v:.1f} s" for v in t],padding=5,fontweight="bold")
ax.set_xticks(x,labels); ax.set_ylim(0,420); ax.set_ylabel("Elapsed training time (s)")
ax.set_title("B. Training time",fontweight="bold")

ax=axs[1,0]
ax.plot(va.epoch,100*va.eval_macro_f1,marker="o",markersize=4,color=colors[2],lw=2)
ax.scatter(best.epoch,100*best.eval_macro_f1,marker="*",s=175,facecolor="#EAB54F",edgecolor="#76561C",zorder=5)
ax.annotate(f"Best: epoch {int(best.epoch)}\n{100*best.eval_macro_f1:.2f}%",xy=(best.epoch,100*best.eval_macro_f1),
            xytext=(11,65),arrowprops={"arrowstyle":"-","color":"#76561C"},fontsize=10)
ax.set_xlim(.5,20.5);ax.set_ylim(45,90);ax.set_xticks([1,5,10,15,20])
ax.set_title("C. Extended LoRA validation Macro-F1",fontweight="bold")
ax.set_xlabel("Epoch");ax.set_ylabel("Validation Macro-F1 (%)")

ax=axs[1,1]
ax.plot(tr.epoch,tr.loss,label="Training loss",color=colors[0],lw=2,marker="o",markersize=3)
ax.plot(va.epoch,va.eval_loss,label="Validation loss",color=colors[2],lw=2,marker="s",markersize=3)
ax.scatter(best.epoch,best.eval_loss,marker="*",s=175,facecolor="#EAB54F",edgecolor="#76561C",zorder=5,label="Best validation F1")
ax.set_xlim(.5,20.5);ax.set_ylim(0,1.1);ax.set_xticks([1,5,10,15,20])
ax.set_title("D. Extended LoRA learning curves",fontweight="bold")
ax.set_xlabel("Epoch");ax.set_ylabel("Cross-entropy loss")
ax.legend(loc="upper right",fontsize=9,frameon=False)
for ax in axs.flat:
    ax.grid(axis="y",color="#E6EBEF",linewidth=.8)
    ax.set_axisbelow(True)
fig.subplots_adjust(top=.855,bottom=.105,left=.09,right=.97,hspace=.53,wspace=.31)
out=a.output/"04_extended_lora_analysis.png"
fig.savefig(out,dpi=300,bbox_inches="tight",pad_inches=.20)
plt.close(fig)
if z:z.close()
print(out)
