"""由归档的实测数值和解析表达式绘图。需要 NumPy、Matplotlib 和 pandas。"""
from .common import *
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch
from matplotlib import ticker,colors
from matplotlib.lines import Line2D
import argparse
ART=PAPER/'Figures'
ART.mkdir(parents=True,exist_ok=True)
VIEW=CACHE/'figures'
VIEW.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],
   'font.size':9.5,'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
   'axes.labelsize':9.5,'axes.titlesize':10,'axes.titleweight':'bold','axes.labelpad':3.0,
   'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,
   'axes.edgecolor':'#3b4651','axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':8.5,
   'legend.columnspacing':1.2,'legend.borderaxespad':.18,'legend.handlelength':2.4,'legend.handletextpad':.48,
   'xtick.labelsize':8.6,'ytick.labelsize':8.6,'xtick.major.size':2.7,'ytick.major.size':2.7,
   'xtick.major.pad':2.1,'ytick.major.pad':2.1,'xtick.major.width':.6,'ytick.major.width':.6,
   'lines.linewidth':1.4,'grid.color':'#d3dce3','grid.linewidth':.48,'grid.alpha':.90,
   'savefig.facecolor':'white','figure.dpi':130,'text.color':'#101820','axes.labelcolor':'#101820'})
N='#172433';B='#176ba1';O='#c64615';T='#087761';V='#824796';G='#65727e';Y='#be810c'
PALETTE={'A':G,'A-V3':T,'Q-CD':V,'C-iter':Y,'proposed':O,'field':B,'previous':'#65518e','curvature':'#207968','dense':N,'truth':N,'V3':T,'proxy':B,'selected':O}
DASH={'truth':'-','A':'--','A-V3':':','field':(0,(5,1.8)),'Q-CD':(0,(2.4,1.3)),'proposed':'-','dense':'-.','previous':':','curvature':'--','C-iter':'-.','V3':':','selected':'-','proxy':'-.'}
LABEL={'A':'Affine','A-V3':'Plane','Q-CD':'Q–CD','C-iter':'Cubic IC','proposed':'Selective','field':'Grid','dense':'Dense','previous':'Strip','curvature':'Curvature','truth':'Target','V3':'Plane','proxy':'Grid','selected':'Selective'}
CASES=['uniform','weak','band0','band30','band60','band75','sine','cross','spot','step']
DESC=['Uniform','Weak wave','Band 0°','Band 30°','Band 60°','Band 75°','Wave','Crossed','Spot','Step']
def panel(ax,letter,txt):
    ax.set_title('('+letter+')  '+txt,pad=5,loc='left',fontsize=9.7)
def df(name):return pd.read_csv(OUT/(name+'.csv'))
def npz(name):
    with np.load(OUT/(name+'.npz')) as z:return dict(z)
def line(ax,x,y,key,**kw):
    prop=dict(color=PALETTE[key],ls=DASH[key],label=LABEL[key],lw=1.60 if key=='proposed' else 1.30)
    return ax.plot(x,y,**{**prop,**kw})[0]
def handles(keys):
    return [Line2D([0],[0],ls=DASH[k],label=LABEL[k],color=PALETTE[k],lw=1.65) for k in keys]
def grid(ax,x=False):
    ax.grid(True,axis='both' if x else 'y')
def save(fig,name):
    # 三种输出共用同一组坐标和数据，审阅图不放入投稿目录。
    fig.savefig(VIEW/(name+'.png'),dpi=150,bbox_inches='tight',pad_inches=.035)
    fig.savefig(ART/(name+'.pdf'),bbox_inches='tight',pad_inches=.045,metadata={'Creator':'Matplotlib','Title':name})
    fig.savefig(ART/(name+'.png'),dpi=600,bbox_inches='tight',pad_inches=.045)
    plt.close(fig)
def field(a,v):
    return v.reshape(len(np.unique(a['y'])),len(np.unique(a['x'])))
def lims(a):
    return [a['x'].min()-5,a['x'].max()+5,a['y'].max()+5,a['y'].min()-5]
def stripbar(fig,ax,im,ticks,scale=1,pad=.06):
    cb=fig.colorbar(im,ax=ax,orientation='horizontal',pad=pad,shrink=scale,aspect=25,fraction=.075,ticks=ticks,extend='neither')
    cb.ax.tick_params(labelsize=8.1,pad=1.5,length=1.75)
    cb.outline.set_linewidth(.45)
    return cb
def flow():
    a=npz('sample_band30_4')
    sel=a['selected']==1
    est=a['gauge']+a['mix']*(a['e']-a['gauge'])+a['weight']*a['pred']
    fig=plt.figure(figsize=(6.55,4.65))
    gs=fig.add_gridspec(2,3,left=.055,right=.993,top=.795,bottom=.05,wspace=.16,hspace=.33)
    stages=[('Affine fit','128 threads per subset'),('Grid estimates','256 threads per block'),
            ('Score and sort','Positive scores only'),('Cubic residual','288 threads per fit')]
    for k,(t1,t2) in enumerate(stages):
        x=.025+k*.252
        px=fig.add_axes([x,.863,.207,.118]);px.set_axis_off()
        px.add_patch(Rectangle((0,0),1,1,fill=False,ec='#465765',lw=1.1,transform=px.transAxes))
        px.text(.5,.68,t1,ha='center',va='center',fontweight='bold',fontsize=9.5)
        px.text(.5,.265,t2,ha='center',va='center',fontsize=8.15)
        if k<3:fig.add_artist(FancyArrowPatch((x+.208,.923),(x+.252,.923),lw=.9,color=N,arrowstyle='-|>',mutation_scale=8,transform=fig.transFigure))
    maps=[('Affine slope (%)',a['e']*100,'viridis',-.4,5.6,[0,2,4]),
        ('Plane slope (%)',a['gauge']*100,'viridis',-.4,5.6,[0,2,4]),
        ('Prediction (mε)',a['pred']*1e3,'RdBu_r',-14,14,[-14,-7,0,7,14]),
        ('Correction weight',a['weight'],'viridis',0,1,[0,.5,1]),
        ('Grid estimate (%)',est*100,'viridis',-.4,5.6,[0,2,4]),
        ('Selective estimate (%)',a['out']*100,'viridis',-.4,5.6,[0,2,4])]
    for j,(name,z,cmap,lo,hi,ticks) in enumerate(maps):
        ax=fig.add_subplot(gs[j//3,j%3])
        im=ax.imshow(field(a,z),interpolation='nearest',extent=lims(a),vmin=lo,vmax=hi,cmap=cmap)
        if j==4:
            ax.scatter(a['x'][sel],a['y'][sel],s=4,lw=.22,facecolor='white',edgecolor='black')
        panel(ax,chr(97+j),name)
        ax.set_xticks([50,180,310]);ax.set_yticks([50,130,210] if j%3==0 else [])
        if j%3==0:ax.set_ylabel('Y (px)')
        if j>=3:
            ax.tick_params(axis='x',top=False)
        stripbar(fig,ax,im,ticks,pad=.16)
    save(fig,'Fig01')
def profiles():
    t=df('band_profiles')
    fig,axes=plt.subplots(2,2,figsize=(6.52,4.35),gridspec_kw={'wspace':.255,'hspace':.49})
    fig.subplots_adjust(left=.076,right=.993,top=.84,bottom=.110)
    methods=['truth','A','A-V3','Q-CD','proposed']
    for j,deg in enumerate((0,30,60,75)):
        sub=t[t.case==f'band{deg}'].groupby('center')[['x',*methods]].mean().sort_values('x')
        ax=axes.flat[j]
        for key in methods:line(ax,sub.x,sub[key]*100,key)
        ax.set_xlim(-41,41);ax.set_xticks([-40,-20,0,20,40])
        ax.set_ylim(*[(-.4,7.2),(-.4,6.3),(-.26,3.8),(-.15,2.15)][j])
        grid(ax);panel(ax,chr(97+j),'Band normal at '+str(deg)+'°')
        if j%2==0:ax.set_ylabel('Axial strain (%)')
        if j>=2:ax.set_xlabel('Normal distance (px)')
    fig.legend(handles=handles(methods),loc='upper center',ncol=5,bbox_to_anchor=(.53,.993))
    save(fig,'Fig02')

def fixed_peak():
    data=df('width_summary')
    fig,axes=plt.subplots(2,2,figsize=(6.56,5.41))
    fig.subplots_adjust(left=.102,right=.985,top=.86,bottom=.147,wspace=.275,hspace=.50)
    for j,key in enumerate(('Q-CD','field')):
        ax=axes[0,j]
        ax.axhline(0,color=N,lw=.8)
        for angle,color,symbol,style in zip([0,30,60,75],[B,T,V,O],['o','s','^','D'],['-','--','-.',':']):
            q=data.query("metric=='rmse' and method==@key and angle==@angle").sort_values('width')
            err=np.vstack([q.hi-q.difference,q.difference-q.lo])
            ax.errorbar(q.fwhm,-q.difference,yerr=err,marker=symbol,ms=3.7,capsize=1.8,color=color,
                        lw=1.20,ls=style,elinewidth=.95,label=str(angle)+'°')
        grid(ax)
        ax.set_ylim(*[(-1200,575),(-58,300)][j])
        if j==0:ax.set_ylabel('RMSE reduction (με)')
        panel(ax,chr(97+j),'Relative to '+LABEL[key])
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,bbox_to_anchor=(.527,.995),
               markerfirst=True,handletextpad=.48,columnspacing=1.5,fontsize=9.2)
    methods=['A','Q-CD','C-iter','field','proposed']
    for j,angle in enumerate((0,75)):
        ax=axes[1,j]
        ax.axhline(100,color=N,lw=.75)
        for key in methods:
            q=data.query("metric=='response' and method==@key and angle==@angle").sort_values('width')
            line(ax,q.fwhm,q['mean']*100,key,marker='o' if key=='proposed' else '.',ms=3.45)
        grid(ax)
        if not j:ax.set_ylabel('Central response (%)')
        ax.set_ylim(26,105)
        ax.set_yticks([40,60,80,100])
        ax.set_xlabel('Band FWHM (px)')
        panel(ax,chr(99+j),'Band normal at '+str(angle)+'°')
    for ax in axes.flat:
        ax.set_xticks([5,10,20,30,40,50,60])
        ax.set_xlim(2,60.4)
    fig.legend(handles=handles(methods),ncol=5,loc='lower center',bbox_to_anchor=(.53,.002),fontsize=8.6)
    save(fig,'Fig03')

def budget():
    data=df('budget_summary')
    fig,axes=plt.subplots(2,2,figsize=(6.58,4.95))
    fig.subplots_adjust(left=.087,bottom=.095,right=.987,top=.94,hspace=.51,wspace=.30)
    ax=axes[0,0]
    groups=['band0','band30','band60','spot']
    for name,title,color,style in zip(groups,['0°','30°','60°','Spot'],[B,O,T,V],['o','s','^','D']):
        q=data[(data.case==name)&(data.method=='proposed')]
        ax.plot(q.cap,q.after/1e3,marker=style,label=title,color=color,ms=3.6)
    ax.legend(ncol=2,loc='upper right',fontsize=8.0,columnspacing=.8,borderpad=.25)
    ax.set(xlabel='Cubic cap (%)',ylabel='Mean RMSE (mε)',xticks=[0,2,5,10,15,20],ylim=(.85,3.30))
    panel(ax,'a','Work limit');grid(ax)
    ax=axes[0,1]
    tab=df('allocation_summary')
    subset=tab[(tab.cap==20)&(tab.method=='random_active')].set_index('case').loc[CASES[2:]]
    xpos=np.arange(len(subset))
    ax.axvline(0,color=G,lw=.8)
    ax.errorbar(subset.contrast,xpos,xerr=np.vstack([subset.contrast-subset.lo,subset.hi-subset.contrast]),fmt='o',ms=3.7,capsize=2,color=B,lw=1.25)
    ax.set_yticks(xpos,['0°','30°','60°','75°','Wave','Cross','Spot','Step'],fontsize=8.2)
    ax.invert_yaxis();ax.set_xlabel('MSE gain over random (mε²)')
    ax.set_xticks([-1,0,1,2]);ax.set_xlim(-2.1,2.65)
    panel(ax,'b','Equal counts at 20%');ax.grid(axis='x')
    phase=df('phase_summary')
    for i,case in enumerate(['step','step35']):
        ax=axes[1,i]
        p=phase[phase.case==case]
        for key,b in [('A',0),('previous',2),('field',0),('proposed',2),('proposed',20)]:
            q=p[(p.method==('proposed' if key in ['A','field'] else key))&(p.cap==b)]
            style=dict(label=LABEL[key]+(f' {b}%' if b else ''))
            if key=='proposed' and b==2:style.update(ls='--',lw=1.05)
            line(ax,q.offset,q.before/1e3 if key=='A' else q.after/1e3,key,**style)
        grid(ax);ax.set_xticks([.5,2.5,4.5,6.5,8.5])
        ax.set(xlabel='Offset (px)',ylabel='Mean RMSE (mε)')
        panel(ax,chr(99+i),'Step normal at '+('0°' if i==0 else '35°'))
    h,l=axes[1,0].get_legend_handles_labels()
    fig.legend(h,l,ncol=5,loc='lower center',bbox_to_anchor=(.53,-.045),fontsize=8.35,columnspacing=1)
    save(fig,'Fig04')
def challenge():
    data=df('challenge_profiles')
    fig=plt.figure(figsize=(6.56,5.85))
    gs=fig.add_gridspec(3,2,left=.082,right=.986,bottom=.077,top=.915,wspace=.31,hspace=.57,height_ratios=[.92,1.05,1.06])
    ax=fig.add_subplot(gs[0,:])
    z=data[data.case=='Sample15_K250']
    for k in ['truth','A','previous','proposed']:line(ax,z.row,z[k]*100,k)
    for loc,i in [(255,1),(505,2),(755,3)]:
        ax.axvspan(loc-15,loc+15,color=G,alpha=.12)
        ax.text(loc+19,5.40,str(i),fontsize=8.5,fontweight='bold',ha='left')
    panel(ax,'a','K250 at a 20% cap')
    ax.set(xlabel='Reference row (px)',ylabel='Axial strain (%)',xlim=(50,940),ylim=(-.7,6.4),xticks=[100,200,300,400,500,600,700,800,900])
    grid(ax)
    fig.legend(*ax.get_legend_handles_labels(),ncol=4,bbox_to_anchor=(.545,1.0),loc='upper center')
    ax=fig.add_subplot(gs[1,0])
    k=df('k250_rows')
    k=k[(k.cap==2)&(k.domain=='grid')]
    for key,tag in [('previous','strip'),('proposed','extra')]:
        q=k[k.method==tag]
        ax.bar(q.row+(-2 if key=='previous' else 2),q.selected,width=4,color=PALETTE[key],label=LABEL[key])
    ax.set_yscale('linear')
    ax.set(xlim=(195,805),xticks=[250,375,500,625,750],xlabel='Reference row (px)',ylabel='Fits per row')
    grid(ax);ax.legend(loc='upper left',fontsize=8.2);panel(ax,'b','K250 at a 2% cap')
    ax=fig.add_subplot(gs[1,1])
    w=df('wave')
    w=w[w.case=='Star6_deformed']
    for key in ['curvature','previous','proposed']:
        v=w[w.method==key].sort_values('wavelength')
        line(ax,v.wavelength,v.picked.rolling(7,min_periods=1,center=True).mean()/43*100,key)
    ax.axvspan(10,40,color=G,alpha=.115)
    ax.set(xlim=(10,300),xticks=[40,100,150,200,250,300],xlabel='Wavelength (px)',ylabel='Fitted nodes (%)',ylim=(-3,103))
    ax.legend(loc='upper right',fontsize=8.0);grid(ax);panel(ax,'c','Star 6 allocation')
    ax=fig.add_subplot(gs[2,:])
    for key in ['A','field','curvature','previous','proposed','C-iter']:
        v=w[(w.method==key)&w.ratio.notna()].sort_values('wavelength')
        line(ax,v.wavelength,100*v.ratio.rolling(5,min_periods=1,center=True).median(),key,lw=1.38 if key=='proposed' else 1.12)
    ax.axhline(100,color=N,lw=.6,alpha=.6)
    ax.set(xlim=(40,300),xticks=[40,80,110,150,200,250,300],xlabel='Wavelength (px)',ylabel='Amplitude (%)',ylim=(48,105))
    ax.legend(loc='lower right',ncol=3,columnspacing=1.3);grid(ax)
    panel(ax,'d','Star 6 response at a 20% cap')
    save(fig,'Fig05')
def aluminum():
    a=npz('aa120')
    fig=plt.figure(figsize=(6.55,5.37))
    gs=fig.add_gridspec(3,2,left=.075,right=.993,bottom=.119,top=.975,wspace=.19,hspace=.48,height_ratios=[1,1,1.27])
    axset=[fig.add_subplot(gs[j//2,j%2]) for j in range(4)]
    ims=[('Affine slope (%)',a['A']*100,a['ok'],'viridis',-.25,4.9,[0,1,2,3,4]),
         ('Selective − affine (mε)',(a['selected']-a['A'])*1e3,a['ok'],'RdBu_r',-6,6,[-6,-3,0,3,6]),
         ('Affine closure (mε)',a['err_A']*1e3,a['use_valid'],'RdBu_r',-4,4,[-4,-2,0,2,4]),
         ('Selective closure (mε)',a['err_selected']*1e3,a['use_valid'],'RdBu_r',-4,4,[-4,-2,0,2,4])]
    for j,(ax,(label,z,ok,cmap,low,high,ticks)) in enumerate(zip(axset,ims)):
        ax.set_facecolor('#d5dbe0')
        im=ax.imshow(field(a,np.where(ok,z,np.nan)),extent=lims(a),interpolation='none',aspect='equal',vmin=low,vmax=high,cmap=cmap)
        if j==0:
            m=a['pick']&ok
            ax.scatter(a['x'][m],a['y'][m],facecolors='none',edgecolors='white',linewidths=.44,s=5.3)
        panel(ax,chr(97+j),label)
        ax.set_xticks([500,700,900,1100,1250]);ax.set_yticks([230,320,410] if j%2==0 else [])
        if j%2==0:ax.set_ylabel('Column (px)')
        stripbar(fig,ax,im,ticks,.86,pad=.215).ax.tick_params(length=2,pad=.8)
    ax=fig.add_subplot(gs[2,:])
    q=df('aa_1e-1mac01_triples')
    sub=q[q.scope=='valid']
    s=q[(q.scope=='expensive')&(q.n>0)]
    for key in ['A','V3','proxy','selected']:
        line(ax,sub.start,sub[key+'_rms']/1e3,key,lw=1.20)
    ax.scatter(s.start,np.ones(len(s))*.07,s=8,c=N,marker='|',lw=.7,label='Any fit')
    ax.set(xlim=(0,124),xlabel='First frame of the three-frame window',ylabel='Closure RMS (mε)',ylim=(0,2.3))
    panel(ax,'e','All evaluable windows in mac01');grid(ax)
    ax.legend(loc='upper left',ncol=3,fontsize=8.3)
    save(fig,'Fig06')
def perforated():
    a=npz('clover70')
    m=a['ok']&a['roi']
    fig,axes=plt.subplots(2,2,figsize=(6.54,5.80))
    fig.subplots_adjust(left=.085,right=.989,bottom=.064,top=.949,wspace=.19,hspace=.30)
    images=[('Affine slope (mε)',a['A']*1000,'viridis',-2,16,[0,4,8,12,16]),
         ('Selective − affine (mε)',(a['selected']-a['A'])*1000,'RdBu_r',-1.5,1.5,[-1.5,-.75,0,.75,1.5]),
         ('Affine − UFreckles (mε)',(a['A']-a['ref'])*1000,'RdBu_r',-1.5,1.5,[-1.5,-.75,0,.75,1.5]),
         ('Selective − UFreckles (mε)',(a['selected']-a['ref'])*1000,'RdBu_r',-1.5,1.5,[-1.5,-.75,0,.75,1.5])]
    for j,(ax,(title,val,cmap,low,high,ticks)) in enumerate(zip(axes.flat,images)):
        ax.set_facecolor('#e3e8ea')
        im=ax.imshow(field(a,np.where(m,val,np.nan)).T,extent=[845,5755,4255,245],interpolation='none',cmap=cmap,vmin=low,vmax=high)
        if j in (0,1):
            mark=(a['old'] if j==0 else a['w']>0)&m
            ax.scatter(a['y'][mark],a['x'][mark],s=1.35,color='#fffefe' if j==0 else N,lw=0,alpha=.9)
        ax.set_xticks([1000,2500,4000,5500]);ax.set_yticks([500,1500,2500,3500] if j%2==0 else [])
        if j%2==0:ax.set_ylabel('Row (px)')
        panel(ax,chr(97+j),title)
        stripbar(fig,ax,im,ticks,scale=.89,pad=.143)
    save(fig,'Fig08')
def gauge_agreement():
    fig,axes=plt.subplots(2,2,figsize=(6.48,5.22))
    fig.subplots_adjust(left=.115,right=.986,bottom=.125,top=.856,hspace=.42,wspace=.28)
    data=df('gauge_aa')
    for idx,(ref,title) in enumerate([('Q21','20 px gauge, quadratic 21 px'),('Q31','20 px gauge, quadratic 31 px'),
                                     ('A','20 px gauge, affine 31 px'),('time','Three-frame closure')]):
        ax=axes.flat[idx]
        lo=.004 if ref=='time' else .125
        hi=32
        ax.plot([lo,hi],[lo,hi],lw=1,ls='--',color=N,zorder=0)
        for seq,color,marker in [('mac02',B,'o'),('mac01',O,'^'),('mes01',V,'s')]:
            if ref=='time':
                t=df('aa_1e-1'+seq+'_triples')
                t=t[(t.scope=='expensive')&(t.n>0)]
                out=t.selected_rms
            else:
                t=data[(data.series=='1e-1'+seq)&(data.reference==ref)&(data.scope=='affected')&(data.n>0)]
                out=t.S_rms
            x=t.A_rms/1.e3;y=out/1.e3
            assert min(x.min(),y.min())>lo and max(x.max(),y.max())<hi
            ax.scatter(x,y,label=seq,s=10 if seq=='mac02' else 15,marker=marker,color=color,
                       lw=.35,edgecolor='white',alpha=.78)
        ax.set(xscale='log',yscale='log',xlim=(lo,hi),ylim=(lo,hi))
        tick=[.01,.1,1,10] if ref=='time' else [.2,.5,1,2,5,10,20]
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_major_locator(ticker.FixedLocator(tick))
            axis.set_major_formatter(ticker.FuncFormatter(lambda v,p:f'{v:g}'))
            axis.set_minor_locator(ticker.NullLocator())
        grid(ax,True)
        if idx>=2:ax.set_xlabel('Affine RMS (mε)')
        if idx%2==0:ax.set_ylabel('Selective RMS (mε)')
        panel(ax,chr(97+idx),title)
    fig.legend(*axes[0,0].get_legend_handles_labels(),bbox_to_anchor=(.55,.994),loc='upper center',
               scatterpoints=1,markerscale=1.6,ncol=3,handletextpad=.2)
    save(fig,'Fig07')
def ideal():
    d=df('ideal_response')
    fig,axes=plt.subplots(1,2,figsize=(6.55,2.60))
    fig.subplots_adjust(left=.079,right=.988,top=.78,bottom=.169,wspace=.20)
    for j,angle in enumerate([0,60]):
        sub=d[d.theta==angle]
        ax=axes[j]
        for key,col in [('A','affine'),('A-V3','plane'),('field','field'),('dense','cubic')]:
            line(ax,sub.period,sub[col],key)
        grid(ax)
        ax.set(xlim=(20,150),ylim=(-.2,1.16),xlabel='Wavelength (px)',xticks=[20,40,60,80,100,125,150],yticks=[0,.25,.5,.75,1])
        ax.axvspan(20,40,color=G,alpha=.085)
        if not j:ax.set_ylabel('Signed response')
        panel(ax,chr(97+j),'Wave normal at '+str(angle)+'°')
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,['Affine','Plane','Affine + prediction','Cubic projection'],ncol=4,bbox_to_anchor=(.53,1.0),loc='upper center')
    save(fig,'FigS1')
def hybrid():
    t=df('measured_texture').query('region=="joint"')
    fig,axes=plt.subplots(2,2,figsize=(6.53,4.7))
    fig.subplots_adjust(left=.083,right=.985,top=.852,bottom=.116,wspace=.26,hspace=.46)
    for j,deg in enumerate((0,30,60)):
        q=t[t.angle==deg].groupby('peak').mean(numeric_only=True)
        ax=axes.flat[j]
        for key in ['A','A-V3','Q-CD','field','proposed']:
            line(ax,100*q.index,q[key]/1e3,key,marker='o' if key=='proposed' else None,ms=3)
        if j%2==0:ax.set_ylabel('Mean RMSE (mε)')
        panel(ax,chr(97+j),f'Band normal at {deg}°')
    ax=axes.flat[-1]
    for deg,m,c in zip([0,30,60],['s','o','^'],[N,T,O]):
        q=t[t.angle==deg].groupby('peak').mean(numeric_only=True)
        ax.plot(q.index*100,q.picked/q.total*100,label=str(deg)+'°',color=c,marker=m,ms=3.8)
    ax.set_ylabel('Fitted nodes (%)');ax.legend(loc='upper left',ncol=1)
    panel(ax,'d','Cubic work')
    for j,ax in enumerate(axes.flat):
        ax.set_xscale('log')
        ax.set_xticks([.1,.25,.5,1,2,4,6],['0.1','0.25','0.5','1','2','4','6'])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        if j>1:ax.set_xlabel('Imposed peak magnitude (%)')
        grid(ax)
    fig.legend(*axes[0,0].get_legend_handles_labels(),bbox_to_anchor=(.525,1.009),loc='upper center',ncol=5)
    save(fig,'FigS2')
def coverage():
    fig,axes=plt.subplots(3,2,figsize=(6.55,5.75),gridspec_kw={'width_ratios':[1.38,1]})
    fig.subplots_adjust(left=.087,right=.99,top=.891,bottom=.094,wspace=.29,hspace=.45)
    for j,seq in enumerate(('mac01','mac02','mes01')):
        allq=df('aa_1e-1'+seq+'_triples')
        for i,key in enumerate(('valid','expensive')):
            sub=allq[allq.scope==key]
            ax=axes[j,i]
            for name in ['A','V3','proxy','selected']:
                if not i:
                    line(ax,sub.start,sub[name+'_rms']/1e3,name,lw=.85)
                else:
                    data=np.sort(sub[name+'_rms'].dropna().values)/1e3
                    line(ax,data,np.arange(1,len(data)+1)/len(data),name)
            if not i:
                ax.set_yscale('log')
                ax.set_ylabel('RMS (mε)')
                ax.set_xlim(0,sub.start.max())
                ax.set_ylim(.006,32)
                if j==2:ax.set_xlabel('Window start')
            else:
                ax.set_xscale('log')
                ax.set_xlim(.004,40)
                ax.set_ylim(0,1.03)
                ax.set_yticks([0,.25,.5,.75,1])
                if j==2:ax.set_xlabel('RMS at affected nodes (mε)')
            grid(ax)
            panel(ax,chr(97+j*2+i),seq+('   All nodes' if not i else '   Cumulative fraction'))
    fig.legend(handles=handles(['A','V3','proxy','selected']),bbox_to_anchor=(.525,.997),loc='upper center',ncol=4)
    save(fig,'FigS3')
def time_panels():
    t=df('timing_summary');cuts=df('timing_contrasts')
    fig,axes=plt.subplots(1,2,figsize=(6.55,2.75))
    fig.subplots_adjust(left=.13,right=.98,bottom=.18,top=.77,wspace=.2)
    names=['Sample14_L5','Sample15_K250','Star4_deformed','Star6_deformed','CLOVER70']
    y=np.arange(5)
    for j,key in enumerate(('compute_ms','total_ms')):
        ax=axes[j]
        ax.axvline(1,color=G,lw=.7)
        for k,(item,c,m) in enumerate([('field',B,'s'),('proposed',O,'o'),('mixed',T,'^'),('dense',N,'D')]):
            base=t[t.method=='A'].set_index('case').loc[names][key].to_numpy()
            z=t[t.method==item].set_index('case').loc[names]
            value=z[key].to_numpy()/base
            ax.errorbar(value,y+(k-1.5)*.19,xerr=[value-z[key+'_q1'].to_numpy()/base,z[key+'_q3'].to_numpy()/base-value],
                label='Mixed' if item=='mixed' else LABEL[item],color=c,marker=m,ms=3.5,ls='none',capsize=1.5,lw=1)
        ax.set_yticks(y,['L5','K250','Star 4','Star 6','CLOVER'] if not j else ['']*5)
        ax.set_xlabel('Time relative to affine')
        ax.invert_yaxis()
        ax.set_xlim(.24,1.96)
        ax.set_xticks([.5,1,1.5])
        ax.grid(axis='x')
        panel(ax,chr(97+j),['Device computation','Decoded image to host result'][j])
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='upper center',bbox_to_anchor=(.55,.99))
    save(fig,'FigS4')
if __name__=='__main__':
    funcs=[flow,profiles,fixed_peak,budget,challenge,aluminum,gauge_agreement,perforated,ideal,hybrid,coverage,time_panels]
    parser=argparse.ArgumentParser()
    parser.add_argument('figures',nargs='*')
    args=parser.parse_args()
    for func in funcs:
        if not args.figures or func.__name__ in args.figures:
            func();print(func.__name__,flush=True)
