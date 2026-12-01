import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["TeX Gyre Termes","Times New Roman"],"mathtext.fontset":"stix","pdf.fonttype":42,"font.size":9,
    "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8a8a85","axes.linewidth":0.6,
    "xtick.color":"#55554f","ytick.color":"#55554f","axes.labelcolor":"#1f1f1d","axes.grid":True,
    "grid.color":"#e4e3de","grid.linewidth":0.5,"legend.frameon":False})
INK="#1f1f1d"; CM="#2a78d6"; CS="#eb6834"
# usage: python make_fig3.py <engine_subsample_moves.csv.gz> <eng14.json>
import sys
T=pd.read_csv(sys.argv[1]) if len(sys.argv)>1 else pd.read_pickle("eng14_moves.pkl"); R=json.load(open(sys.argv[2] if len(sys.argv)>2 else "eng14.json"))
dec=lambda x: pd.qcut(x.rank(method="first"),10,labels=False)+1
T["dm"]=T.groupby("cell").entropy.transform(dec); T["ds"]=T.groupby("cell").sf_entropy.transform(dec)
fig,ax=plt.subplots(1,2,figsize=(7.16,2.75),constrained_layout=True,gridspec_kw={"width_ratios":[1,1.05]})
a=ax[0]
for k,c,lab in (("dm",CM,"Maia-3 entropy"),("ds",CS,"Stockfish entropy")):
    g=T.groupby(k).is_blunder.mean()*100
    a.plot(g.index,g.values,color=c,lw=1.8,marker="o",ms=3.5,label=lab)
    a.annotate(f"{g.iloc[-1]:.1f}%",(10,g.iloc[-1]),xytext=(5,0),textcoords="offset points",va="center",fontsize=7.5,color=c)
    a.annotate(f"{g.iloc[0]:.1f}%",(1,g.iloc[0]),xytext=(0,7 if k=="ds" else -9),textcoords="offset points",va="center",ha="center",fontsize=7.5,color=c)
a.set_xlim(0.5,10.9); a.set_xticks(range(1,11)); a.set_xlabel("Entropy decile (within cell; 1 = lowest)"); a.set_ylabel("Blunder rate (%)")
a.set_ylim(-0.8,16.5); a.set_title("(a)",loc="left",fontsize=9,color=INK); a.legend(loc="lower center",bbox_to_anchor=(0.36,0.0),ncol=1,fontsize=8)
b=ax[1]
cells=[c for c in R if c.startswith(("blitz","rapid"))]
order=sorted(cells,key=lambda c:(c.split("_")[1],c.split("_")[0]))
y=np.arange(len(order))[::-1]
for yi,c in zip(y,order):
    rm,rs=R[c]["rho_maia"][0],R[c]["rho_sf"][0]
    b.plot([rs,rm],[yi,yi],color="#c9c8c2",lw=1.2,zorder=1)
    b.plot(rm,yi,"o",color=CM,ms=4.5,zorder=3); b.plot(rs,yi,"o",color=CS,ms=4.5,zorder=3)
b.set_yticks(y); b.set_yticklabels([("Blitz " if c.startswith("blitz") else "Rapid ")+c.split("_")[1].replace("-","–") for c in order],fontsize=7.5)
b.set_xlim(0,0.37); b.set_xlabel(r"Spearman $\rho$ with centipawn loss"); b.set_title("(b)",loc="left",fontsize=9,color=INK); b.grid(axis="y",visible=False)
b.tick_params(axis="y",length=0)
fig.savefig("Fig3_engine_comparison.png",dpi=300); fig.savefig("Fig3_engine_comparison.pdf"); print("ok")
