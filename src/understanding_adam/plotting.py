"""Matplotlib figures generated directly from simulation outputs."""
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np

from .experiments import LANDSCAPES, METHODS, objective

LN10 = math.log(10.)
COLORS = ("#147d92", "#df8244", "#465fa7")
LABELS = {"gd":"GD", "momentum":"Momentum", "adam":"Adam"}
plt.rcParams.update({"font.size":10, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.grid":True,
                     "grid.alpha":.18, "svg.fonttype":"none",
                     "figure.facecolor":"white", "axes.facecolor":"white"})


def save(fig, root: Path, name: str):
    fig.savefig(root/f"{name}.svg", bbox_inches="tight", metadata={"Date":None})
    plt.close(fig)


def loss_line(ax, a, label, color):
    ax.plot(a.column("iteration"), a.column("log_loss")/LN10,
            label=label, color=color, lw=1.5)
    ax.set(xlabel="Iteration", ylabel=r"$\log_{10} L$")


def rates(runs, root):
    fig, ax = plt.subplots(figsize=(9,3.8), layout="constrained")
    fig.suptitle("Exponential loss decay on degenerate polynomials", fontweight="bold")
    for (k,a), c in zip(runs.items(),COLORS):
        loss_line(ax,a,f"k = {k}",c)
    ax.legend()
    save(fig,root,"rates")


def convergence(runs, root):
    fig, axes = plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    fig.suptitle("Gradient descent, momentum and Adam",fontweight="bold")
    for k, ax in zip((2,4),axes):
        for m,c in zip(METHODS,COLORS):
            loss_line(ax,runs[k,m],LABELS[m],c)
        ax.set_title(f"Polynomial degree {k}")
        ax.legend()
    save(fig,root,"convergence")


def regimes(runs, root):
    fig, axes = plt.subplots(2,3,figsize=(12,6.6),layout="constrained")
    fig.suptitle("Three regimes of Adam",fontweight="bold")
    for j,((b,a),title) in enumerate(zip(runs.items(),("Stable","Spikes","Oscillations"))):
        ax = axes[0,j]
        loss_line(ax,a,"Loss",COLORS[0])
        ax.set_title(f"{title} | beta2 = {b}")
        ax = axes[1,j]
        t = a.column("iteration")
        ax.plot(t,a.column("log_v")/LN10,label="Second moment",color=COLORS[1])
        ax.plot(t,2*a.column("log_abs_g")/LN10,label="Squared gradient",color=COLORS[2])
        ax.set(xlabel="Iteration",ylabel="log10 magnitude")
        ax.legend(fontsize=8)
    save(fig,root,"regimes")


def epsilon(runs,root):
    fig, ax = plt.subplots(figsize=(9,3.8),layout="constrained")
    fig.suptitle("Finite epsilon limits acceleration",fontweight="bold")
    for (eps,a),c in zip(runs.items(),COLORS):
        loss_line(ax,a,f"epsilon = {eps:g}",c)
    ax.legend()
    save(fig,root,"epsilon")


def phase(rows,n,steps,k,label,root):
    fig, axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
    fig.suptitle(f"k = {k} | {n} x {n} configurations | {steps:,} iterations",
                 fontweight="bold")
    betas = np.linspace(.03,.99,n)
    region = (rows[:,4]+rows[:,3]).reshape(n,n)
    cmap = ListedColormap(["#ce795a","#e9bf6e","#35999a"])
    norm = BoundaryNorm([-.5,.5,1.5,2.5],3)
    im = axes[0].pcolormesh(betas,betas,region,cmap=cmap,norm=norm,shading="nearest")
    bar = fig.colorbar(im,ax=axes[0],ticks=[0,1,2],shrink=.8)
    bar.ax.set_yticklabels(["No fixed point","Unstable","Stable"])
    axes[0].set_title("Local theory")
    for ax, col, title, low, high in [
        (axes[1],6,"Final log10 loss",-100,0),
        (axes[2],7,"Max log10(v / g²)",0,50)]:
        im = ax.pcolormesh(betas,betas,rows[:,col].reshape(n,n),cmap="viridis",
                          vmin=low,vmax=high,shading="nearest")
        ax.set_title(title)
        fig.colorbar(im,ax=ax,shrink=.8,extend="both")
    for ax in axes:
        ax.set(xlabel="beta2",ylabel="beta1",aspect="equal")
        ax.grid(False)
    save(fig,root,f"{label}_k{k}")


def bifurcation(points,escaped,max_gamma,name,root):
    fig,ax = plt.subplots(figsize=(10,3.8),layout="constrained")
    fig.suptitle("Bifurcation of the effective-step recurrence",fontweight="bold")
    ax.scatter(points[:,0],points[:,1],s=.7,color=COLORS[0],alpha=.5,rasterized=True)
    ax.scatter(escaped,np.full_like(escaped,2.),marker="|",s=12,color=COLORS[1],
               label="Escaped interval (if present)")
    ax.axvline(4,ls="--",color="#475569",label="Local stability boundary")
    ax.set(xlim=(1,max_gamma),ylim=(0,2.04),xlabel="Growth factor gamma",ylabel="Effective step u")
    ax.legend(fontsize=8)
    save(fig,root,name)


def mixed(runs,root):
    fig, axes = plt.subplots(2,2,figsize=(10,7),layout="constrained")
    fig.suptitle("Convergence on mixed-curvature landscapes",fontweight="bold")
    for k,ax in enumerate(axes.flat):
        for m,c in zip(METHODS,COLORS):
            a = runs[k,m]
            ax.plot(a[:,0],a[:,3],color=c,label=LABELS[m])
        ax.set(title=LANDSCAPES[k],xlabel="Iteration",ylabel="log10 loss")
        ax.legend(fontsize=8)
    save(fig,root,"mixed")


def trajectories(runs,root):
    fig, axes = plt.subplots(2,2,figsize=(9,8),layout="constrained")
    fig.suptitle("Optimization trajectories",fontweight="bold")
    grid = np.linspace(-1.25,1.25,180)
    x,y = np.meshgrid(grid,grid)
    for k,ax in enumerate(axes.flat):
        z,_,_ = objective(k,x,y)
        ax.contour(x,y,z,levels=[.001,.01,.05,.15,.4,1.],colors="#c5ceda",linewidths=.8)
        for m,c in zip(METHODS,COLORS):
            a = runs[k,m]
            ax.plot(a[:,1],a[:,2],color=c,label=LABELS[m],lw=1.5)
            ax.scatter(a[-1,1],a[-1,2],color=c,s=14)
        ax.scatter(.8,1.1,color="#17283c",s=18)
        ax.scatter(0,0,facecolor="white",edgecolor="#17283c",s=25)
        ax.set(title=LANDSCAPES[k],xlabel="x",ylabel="y",xlim=(-1.25,1.25),
               ylim=(-1.25,1.25),aspect="equal")
        ax.legend(fontsize=8)
    save(fig,root,"trajectories")
