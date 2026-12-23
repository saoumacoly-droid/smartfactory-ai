"""Reproduce the dataset summary and EDA visualizations."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .data import ROOT, NUMERIC, TARGET

def run():
    df=pd.read_csv(ROOT/"data"/"synthetic_factory.csv")
    out=ROOT/"artifacts"
    out.mkdir(exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    summary={"rows":len(df),"columns":len(df.columns),"machines":df.machine_id.nunique(),
             "duplicates":int(df.duplicated().sum()),"missing":df.isna().sum().to_dict(),
             "failure_count":int(df[TARGET].sum()),"failure_rate":df[TARGET].mean()}
    (out/"eda_summary.json").write_text(json.dumps(summary,indent=2))
    df[NUMERIC].describe().T.to_csv(out/"sensor_summary.csv")
    # Descriptive full-data plots only after model/threshold selection.
    fig,axes=plt.subplots(2,4,figsize=(13,7))
    for ax,col in zip(axes.flatten(),NUMERIC):
        for label,color in [(0,"#2b8292"),(1,"#cb6240")]:
            ax.hist(df.loc[df[TARGET]==label,col],bins=28,density=True,
                    alpha=.60,label=["No failure","Failure"][label],color=color)
        ax.set_title(col.replace("_"," "))
    axes[1,3].axis("off")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Synthetic sensor distributions by simulated outcome",fontsize=15)
    fig.tight_layout()
    fig.savefig(out/"eda_distributions.png",dpi=145); plt.close(fig)
    corr=df[NUMERIC+[TARGET]].corr()
    fig,ax=plt.subplots(figsize=(9,7))
    im=ax.imshow(corr,cmap="RdBu_r",vmin=-1,vmax=1)
    ax.set_xticks(range(len(corr)),corr.columns,rotation=45,ha="right")
    ax.set_yticks(range(len(corr)),corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            val=corr.iloc[i,j]
            ax.text(j,i,f"{val:.2f}",ha="center",va="center",fontsize=8,
                    color="white" if abs(val)>.6 else "black")
    fig.colorbar(im,ax=ax,shrink=.8)
    ax.set_title("Correlation matrix | all synthetic snapshots")
    fig.tight_layout(); fig.savefig(out/"eda_correlation.png",dpi=145); plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=="__main__": run()
