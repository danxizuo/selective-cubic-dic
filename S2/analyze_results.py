"""由保存的测点结果生成预算扫描及误差分解，不重新求解图像。"""
from pathlib import Path
import csv, argparse
import numpy as np


def rows_at_budget(folder):
    for path in sorted(folder.glob('Sample*.npz')):
        a=np.load(path)
        m=a['common_valid']
        s=a['selected']
        valid_count=int(m.sum())
        base=(a['e']-a['et'])*1e6
        inc=a['de']*1e6
        rank=np.flatnonzero(s)
        rank=rank[np.argsort(-a['curv'][rank],kind='stable')]
        for pct in (0,2,5,10,15,20):
            sel=np.zeros(len(s),bool)
            sel[rank[:int(len(s)*pct/100)]]=True
            h=np.where(sel,inc,0)
            mse0=np.mean(base[m]**2)
            linear=np.mean(2*base[m]*h[m])
            quadratic=np.mean(h[m]**2)
            mse1=np.mean((base[m]+h[m])**2)
            assert np.isclose(mse0+linear+quadratic,mse1)
            yield dict(case=path.stem,budget_pct=pct,valid=valid_count,
                       corrected=int(np.sum(sel&m)),percent_corrected=100*np.sum(sel&m)/valid_count,
                       rmse_baseline_ue=np.sqrt(mse0),rmse_corrected_ue=np.sqrt(mse1),
                       change_pct=100*(np.sqrt(mse1/mse0)-1),cross_term_ue2=linear,increment_term_ue2=quadratic)


def plot(in_dir,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#abb7bf',
                         'axes.labelcolor':'#293b4e','xtick.color':'#33465a','ytick.color':'#33465a'})
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.8),layout='constrained')
    teal,slate,red='#087b73','#425977','#bc502e'
    a,b=axes
    for ax in axes:
        ax.grid(axis='y',linewidth=.6,color='#dce3e6')
        ax.set_axisbelow(True)
    a.axhline(0,color='#8a9aa6',lw=.9)
    for tag,col,label,marker in [('Sample14',red,'Sample 14  (3 cases)','o'),('Sample15',teal,'Sample 15  (8 cases)','s')]:
        vals=[[r for r in rows if r['case']==t] for t in sorted({r['case'] for r in rows if r['case'].startswith(tag)})]
        X=np.array([r['budget_pct'] for r in vals[0]])
        Y=np.array([[r['change_pct'] for r in seq] for seq in vals])
        a.fill_between(X,Y.min(0),Y.max(0),alpha=.18,color=col,lw=0)
        a.plot(X,np.median(Y,axis=0),color=col,marker=marker,ms=4,lw=1.8,label=label)
    a.set_title('(a)  Strain error relative to affine IC-GN',loc='left',fontsize=11,pad=12)
    a.set(xlabel='Correction budget (% of all points)',ylabel='Change in strain RMSE',xticks=X,ylim=(-17,58))
    a.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    a.legend(loc='center left',frameon=False,fontsize=8,bbox_to_anchor=(.01,.41))
    with (in_dir/'amplitude.csv').open(encoding='utf-8-sig') as fp:
        waves=list(csv.DictReader(fp))
    b.axhline(1,color='#8996a3',lw=1,ls='--')
    for method,label,col in [('affine','Affine IC-GN',slate),('field_gate','Selective correction',teal),('cubic_all','Full correction',red)]:
        series=[w for w in waves if w['case']=='Star4_deformed' and w['method']==method]
        X=np.array([float(w['period_px']) for w in series])
        Y=np.array([float(w['amplitude_ratio']) for w in series])
        b.plot(X,Y,color=col,alpha=.24,lw=.7)
        b.plot(X,[np.median(Y[abs(X-x)<=2.51]) for x in X],color=col,lw=1.75,label=label)
    b.set_title('(b)  Star 4 strain amplitude',loc='left',fontsize=11,pad=12)
    b.set(xlabel='Spatial period (px)',ylabel='Measured / prescribed amplitude',xlim=(40,150),ylim=(.42,1.09))
    b.legend(loc='lower right',frameon=False,fontsize=8)
    fig.savefig(in_dir/'validation.pdf')
    fig.savefig(in_dir/'validation.png',dpi=200)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',nargs='?',type=Path,default=Path(__file__).resolve().parent/'replication')
    args=ap.parse_args()
    text=(args.folder/'run.txt').read_text(encoding='utf-8')
    if ' cap 0.2\n' not in text:
        raise ValueError('预算扫描需要以 --fraction 0.2 运行的结果')
    rows=list(rows_at_budget(args.folder))
    assert len(rows)==66, '请用完整的 14 对图像生成结果'
    with (args.folder/'budget.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(args.folder,rows)


if __name__=='__main__':
    main()
