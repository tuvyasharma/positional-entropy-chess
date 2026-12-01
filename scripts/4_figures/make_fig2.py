import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["TeX Gyre Termes","Times New Roman"],"mathtext.fontset":"stix","pdf.fonttype":42,"font.size":9,
    "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8a8a85","axes.linewidth":0.6,
    "xtick.color":"#55554f","ytick.color":"#55554f","axes.labelcolor":"#1f1f1d","axes.grid":True,
    "grid.color":"#e4e3de","grid.linewidth":0.5,"legend.frameon":False})
INK="#1f1f1d"; MUTED="#6b6a64"
m = pd.read_pickle("moves.pkl")
bands = sorted(m.band.unique())
ramp = ["#86b6ef","#5598e7","#2a78d6","#1c5cab","#184f95","#104281","#0d366b"]
idx = np.linspace(0, len(ramp)-1, len(bands)).round().astype(int)
col = {b: ramp[i] for b, i in zip(bands, idx)}
edges = np.array([0,0.5,1,1.5,2,2.5,3,3.5,99])
m["bin"] = pd.cut(m.entropy, edges, right=False)
mids = [0.25,0.75,1.25,1.75,2.25,2.75,3.25,3.75]
labels = ["0","1","2","3","4","5+"]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.7), constrained_layout=True)
specs = [("centipawn_loss","mean",1,"Mean centipawn loss (pawns)","(a)"),
         ("is_blunder","mean",100,"Blunder rate (%)","(b)"),
         ("best_match","mean",100,"Best-move rate (%)","(c)")]
for a,(v,agg,sc,yl,tag) in zip(ax, specs):
    for b in bands:
        g = m[m.band==b].groupby("bin", observed=False)[v].agg([agg,"size"])
        ok = g["size"] >= 200
        a.plot(np.array(mids)[ok.values], (g[agg]*sc)[ok].values, color=col[b], lw=1.6, marker="o", ms=3, label=b.replace("-","–"))
    a.set_ylabel(yl); a.set_xlabel("Positional entropy (bits)"); a.set_title(tag, loc="left", fontsize=9, color=INK)
    a.set_xticks([0,1,2,3,4]); a.set_xticklabels(["0","1","2","3","3.5+"][:4]+["4"]) if False else a.set_xticks([0,1,2,3,4]); a.set_xlim(0,4)
t = m[m.time_spent>=0]
for s,c in (("blitz","#2a78d6"),("rapid","#eb6834")):
    g = t[t.speed==s].groupby("bin", observed=False).time_spent.agg(["median","size"]); ok=g["size"]>=200
    ax[3].plot(np.array(mids)[ok.values], g["median"][ok].values, color=c, lw=1.6, marker="o", ms=3, label=s.capitalize())
ax[3].set_ylabel("Median time per move (s)"); ax[3].set_xlabel("Positional entropy (bits)"); ax[3].set_title("(d)", loc="left", fontsize=9)
ax[3].set_xticks([0,1,2,3,4]); ax[3].set_xlim(0,4); ax[3].legend(loc="upper left", fontsize=8)
h,l = ax[0].get_legend_handles_labels(); fig.legend(h, l, title="Rating band (panels a–c)", ncol=len(bands), loc="outside upper center", fontsize=8, title_fontsize=8)
fig.savefig("figs/Fig2_error_by_entropy.png", dpi=300); fig.savefig("figs/Fig2_error_by_entropy.pdf")
# bin counts for caption sanity
print(m.groupby("bin",observed=False).size().to_string())
