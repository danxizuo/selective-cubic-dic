"""使用同一计算实例的数值场和剖面绘制图文摘要。"""
from .plots import *
def render():
    a=npz('sample_band30_4')
    sel=a['selected']==1
    assert sel.sum()==115
    t=df('band_profiles')
    z=t[(t.case=='band30')&(t.seed==31001)&(t.noise==4)].sort_values('x')
    assert len(z)>0
    fig=plt.figure(figsize=(7.5,3.0))
    for j,(x,tag,lab) in enumerate([(.015,'e','Affine slope'),(.303,'out','115 cubic fits')]):
        ax=fig.add_axes([x,.27,.272,.555])
        im=ax.imshow(field(a,a[tag])*100,interpolation='nearest',extent=lims(a),vmin=-.5,vmax=5.8,cmap='viridis',aspect='equal')
        if j:
            ax.scatter(a['x'][sel],a['y'][sel],facecolors='white',edgecolors=N,linewidths=.23,s=5)
        ax.set_axis_off()
        ax.set_title(lab,pad=7,fontweight='bold',fontsize=12)
    bar=fig.colorbar(im,cax=fig.add_axes([.047,.203,.492,.048]),orientation='horizontal',ticks=[0,1,2,3,4,5])
    bar.set_label('Axial strain (%)',labelpad=0,fontsize=11)
    bar.ax.tick_params(labelsize=10,pad=2)
    bar.outline.set_linewidth(.35)
    ax=fig.add_axes([.650,.218,.336,.598])
    for k,lab in [('truth','Target'),('A','Affine'),('proposed','Selective')]:
        line(ax,z.x,100*z[k],k,label=lab,lw=1.8)
    ax.set_title('30° band profile',fontsize=12,pad=6)
    ax.set(xlim=(-42,42),ylim=(-.3,6.5),xticks=[-40,-20,0,20,40],yticks=[0,2,4,6])
    ax.tick_params(labelsize=10)
    ax.set_xlabel('Normal distance (px)',fontsize=11,labelpad=1)
    ax.set_ylabel('Strain (%)',fontsize=11,labelpad=2)
    ax.legend(loc='upper right',ncol=1,handlelength=1.15,fontsize=8.1,borderaxespad=.0,columnspacing=.52,handletextpad=.3)
    grid(ax)
    fig.savefig(PAPER/'Graphical_abstract.pdf',dpi=600,metadata={'Title':'Axial slope recovery in a 30 degree band','Creator':'Matplotlib'})
    fig.savefig(VIEW/'Graphical_abstract.png',dpi=150)
    fig.savefig(VIEW/'Graphical_abstract_600.png',dpi=600)
    plt.close(fig)
if __name__=='__main__':render()
