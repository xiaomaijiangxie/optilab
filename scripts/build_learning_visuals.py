"""Generate explanatory scientific figures. All numbers are teaching examples."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle,Polygon

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'dashboard/photo/learning';OUT.mkdir(parents=True,exist_ok=True)
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'font.size':12,'axes.titlesize':13,'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'figure.facecolor':'#faf8f5','axes.facecolor':'#faf8f5','text.color':'#4a4541','axes.labelcolor':'#4a4541','xtick.color':'#7d756d','ytick.color':'#7d756d','axes.edgecolor':'#c8c4ba','savefig.facecolor':'#faf8f5'})
G='#6e8863';B='#6b8c9d';W='#c4a882';R='#b87972';INK='#4a4541'
captions={}
def new(n=1):
    fig,axes=plt.subplots(1,n,figsize=(5.6,3.6),layout='constrained',squeeze=False)
    return fig,list(axes[0])
def save(fig,key,caption):
    fig.savefig(OUT/(key+'.png'),dpi=160);plt.close(fig);captions[key]=caption
def labels(ax,x,y):ax.set_xlabel(x);ax.set_ylabel(y);ax.grid(alpha=.15)
def grid(ax,k=0,perspective=False):
    t=np.linspace(-1,1,200)
    for q in np.linspace(-1,1,9):
        for x,y in [(t,np.full_like(t,q)),(np.full_like(t,q),t)]:
            if perspective:d=1+.35*y;u=x/d;v=y/d
            else:d=1+k*(x*x+y*y);u=x*d;v=y*d
            ax.plot(u,v,color=G,lw=1.4)
    ax.set_aspect('equal');ax.axis('off')
def swatches(ax,colors,names):
    ax.set_xlim(0,len(colors));ax.set_ylim(0,1.5);ax.axis('off')
    for i,(c,name) in enumerate(zip(colors,names)):
        ax.add_patch(Rectangle((i+.08,.45),.84,.7,facecolor=c,edgecolor='#d3d0c8'))
        ax.text(i+.5,.22,name,ha='center',va='center',fontsize=11)

from math import erf
def teaching_edge_response(distance):
    """One shared effective edge response, sampled at different pixel phases."""
    return .5*(1+np.array([erf(float(d)/(.55*np.sqrt(2))) for d in np.asarray(distance).ravel()])).reshape(np.asarray(distance).shape)

fig,axs=plt.subplots(2,2,figsize=(6.4,6.8),height_ratios=[1.35,1],layout='constrained')
fig.set_constrained_layout_pads(h_pad=.16,w_pad=.10)
fig.suptitle('为什么用斜边：让不同行的采样互相补充',fontsize=13)
row_ids=[0,2,4,6];row_colors=[B,G,W,R];centers=np.arange(6)+.5
aligned_positions=[]
for col,angle in enumerate([0,5]):
    top,bottom=axs[:,col];slope=np.tan(np.deg2rad(angle));normal=np.cos(np.deg2rad(angle))
    yy,xx=np.mgrid[:8,:6]+.5
    distances=(xx-(3+slope*(yy-4)))*normal
    top.imshow(teaching_edge_response(distances),cmap='gray',vmin=0,vmax=1,extent=(0,6,8,0),interpolation='nearest')
    for value in range(7):top.plot([value,value],[0,8],color='#b6b0a6',alpha=.45,lw=.5)
    for value in range(9):top.plot([0,6],[value,value],color='#b6b0a6',alpha=.45,lw=.5)
    top.plot([3-4*slope,3+4*slope],[0,8],color=R,lw=1.3,ls='--')
    top.set(xlim=(-1.1,6.15),ylim=(8.1,-.1));top.set_aspect('equal');top.axis('off')
    top.set_title(['竖直边：各行位置相同','斜边：各行位置错开'][col],fontsize=11)
    curve_x=np.linspace(-2,2,250);bottom.plot(curve_x,teaching_edge_response(curve_x),color='#c8c4ba',lw=1.4,zorder=1)
    samples=[]
    for row,color in zip(row_ids,row_colors):
        top.text(-.17,row+.5,f'行{row+1}',ha='right',va='center',fontsize=9,color=color)
        top.scatter(centers,np.full(6,row+.5),s=14,color=color,zorder=3)
        distance=(centers-(3+slope*(row+.5-4)))*normal
        samples.extend(distance)
        if col:bottom.scatter(distance,teaching_edge_response(distance),color=color,s=28,zorder=3,edgecolors='#faf8f5',linewidths=.4)
    aligned_positions.append(np.round(samples,8))
    if not col:
        unique=np.unique(aligned_positions[-1]);bottom.scatter(unique,teaching_edge_response(unique),color=B,s=38,zorder=3)
    bottom.set(xlim=(-2,2),ylim=(-.04,1.04),xticks=[-2,-1,0,1,2],yticks=[0,.5,1])
    bottom.grid(alpha=.15);bottom.tick_params(labelsize=9)
    bottom.set_title(['按边缘对齐 → 样本重合','按边缘对齐 → 样本交错'][col],fontsize=11)
    bottom.set_xlabel('距边缘的距离（像素）',fontsize=9);bottom.set_ylabel('亮度',fontsize=10)
assert len(np.unique(aligned_positions[0]))==6
assert len(np.unique(aligned_positions[1]))==24
fig.supxlabel('下图把各行按距边缘的距离合并；同色点来自同一行。\n两侧亮度曲线相同，斜边能提供更密的采样位置。',fontsize=10,color=G)
save(fig,'slanted-edge','左侧竖直边在各行中处于相同位置，按边缘对齐后，多个样本落在相同距离上。右侧斜边在各行中稍有错开，对齐后，样本填入不同距离位置，能更细致地估计同一条亮度过渡，再用于计算MTF。图中比较的是采样位置，不是两种清晰度。')

f=np.linspace(0,.5,300);mtf=np.exp(-np.log(2)*(f/.18)**2)
for key in ['mtf','mtf50']:
    fig,[ax]=new();ax.plot(f,mtf,color=G,lw=2.5)
    if key=='mtf50':
        ax.plot([0,.18,.18],[.5,.5,0],'--',color=W,lw=1.6);ax.scatter([.18],[.5],color=R,zorder=5);ax.annotate('交点：0.18',(.18,.5),xytext=(.24,.65),arrowprops={'arrowstyle':'->','color':R},fontsize=12)
    ax.set(xlim=(0,.5),ylim=(0,1.08),title='对比度随空间频率的变化');labels(ax,'空间频率（cycles/pixel）','归一化对比度')
    save(fig,key,('从纵轴0.5沿虚线找到曲线交点，再向下读横轴：本例MTF50为0.18 cycles/pixel。' if key=='mtf50' else '横轴f表示条纹有多细，纵轴MTF(f)表示该频率的对比度保留比例。本软件通过“斜边亮度变化（ESF）→求导（LSF）→傅里叶变换、取幅值并归一化”估计这条曲线，实际计算还包含加窗和采样修正。'))
fig,axs=plt.subplots(2,1,figsize=(5.6,4.8),layout='constrained')
x=np.linspace(0,12,1800)
for ax,n in zip(axs,[2,4]):
    pattern=(1+np.cos(2*np.pi*n*x/12))/2
    ax.imshow(pattern[None,:],cmap='gray',vmin=0,vmax=1,extent=(0,12,0,1),aspect='auto',interpolation='nearest')
    ax.set(xlim=(0,12),ylim=(-.1,1.7),yticks=[],xticks=[0,3,6,9,12]);ax.set_xticks(np.arange(13),minor=True)
    ax.grid(which='minor',axis='x',alpha=.18);ax.grid(which='major',axis='x',alpha=.18)
    period=12/n;ax.annotate('',(period,1.22),(0,1.22),arrowprops={'arrowstyle':'<->','color':G,'lw':1.5})
    ax.text(period/2,1.44,'1个周期',ha='center',fontsize=11,color=G)
    ax.set_title(f'{n}个周期 ÷ 12像素 ≈ {n/12:.3f} 周期/像素',fontsize=12)
    ax.set_xlabel('横向位置（像素）',fontsize=10)
fig.supxlabel('亮 → 暗 → 亮 = 1个周期\n同样宽度内，周期越多，条纹越细。',fontsize=11,color=G)
save(fig,'frequency','在同样12像素的宽度内，上图重复2个明暗周期，下图重复4个明暗周期。周期数除以宽度，就是空间频率；下图条纹更细，频率更高。')
fig,axs=plt.subplots(figsize=(5.6,6.2),layout='constrained');ax=axs;ax.set(xlim=(0,10),ylim=(0,10));ax.axis('off')
ax.text(.25,9.65,'① 先看懂0.5：一个周期跨2个像素间距',fontsize=12,weight='bold',va='top')
for i,(shade,word) in enumerate([(.97,'亮'),(.03,'暗'),(.97,'亮')]):
    left=1.8+2.5*i;ax.add_patch(Rectangle((left,8.0),1.4,1.1,facecolor=(shade,)*3,edgecolor='#b7b7ab',lw=1))
    ax.text(left+.7,8.55,word,color=INK if shade>.5 else 'white',ha='center',va='center',fontsize=14)
    ax.text(left+.7,7.75,f'像素{i}',ha='center',fontsize=11)
ax.annotate('',(7.5,7.3),(2.5,7.3),arrowprops={'arrowstyle':'<->','color':G,'lw':1.5})
ax.plot([5,5],[7.2,7.4],color=G);ax.text(5,6.92,'亮 → 暗 → 再次变亮 = 1个周期',ha='center',fontsize=11)
ax.text(5,6.48,'1个周期 ÷ 2个像素间距 = 0.5 周期/像素',ha='center',fontsize=11,color=G)
ax.text(.25,5.8,'② 再看为什么太密会被记错',fontsize=12,weight='bold')
positions=np.arange(9);continuous=np.linspace(-.5,8.5,1800)
coarse=(1+np.cos(2*np.pi*.25*positions))/2;fine=(1+np.cos(2*np.pi*.75*positions))/2
assert np.allclose(coarse,fine,atol=1e-12),'Aliasing demo samples must match'
for freq,base,label in [(.25,4.25,'原图较粗：0.25 周期/像素'),(.75,2.85,'原图很密：0.75 周期/像素，超过0.5')]:
    band=(1+np.cos(2*np.pi*freq*continuous))/2
    ax.imshow(band[None,:],cmap='gray',vmin=0,vmax=1,extent=(.6,9.4,base,base+.65),aspect='auto',interpolation='nearest')
    ax.text(.6,base+.88,label,fontsize=11)
    for i in positions:
        px=.6+(i+.5)*8.8/9;ax.plot([px,px],[base+.61,base+.75],color=R,lw=1.4)
ax.text(.6,2.25,'红色短线处取样 → 两者的像素记录相同',fontsize=11,color=G)
for i,value in enumerate(coarse):
    ax.add_patch(Rectangle((.6+i*8.8/9,1.25),8.8/9,.65,facecolor=(value,)*3,edgecolor='#b7b7ab',lw=.6))
    ax.text(.6+(i+.5)*8.8/9,1.02,str(i),ha='center',fontsize=9)
ax.text(5,.45,'细条纹可能被当成粗条纹，这就叫“混叠”。',ha='center',fontsize=11,weight='bold')
save(fig,'nyquist','上图“亮→暗→亮”跨2个像素间距，完成1个周期。下图按红线位置作理想点取样：细条纹与粗条纹留下相同记录，因此可能把细节记错。')

fig,[ax]=new();colors=['#735244','#c29682','#627a9d','#576c43','#8580b1','#67bdaa','#d67e2c','#505ba6','#c15a63','#5e3c6c','#9dbc40','#e0a32e','#383d96','#469449','#af363c','#e7c71f','#bb5695','#08859f']+['#f2f2ed','#c8c8c5','#a0a09d','#7b7b79','#555554','#303030']
for i,c in enumerate(colors):ax.add_patch(Rectangle((i%6,3-i//6),.9,.9,facecolor=c))
ax.set(xlim=(-.1,6),ylim=(-.15,4.1));ax.set_aspect('equal');ax.axis('off');ax.set_title('24色块布局示意')
save(fig,'colorchecker','上三行是18个彩色色块，下方一行是6个中性灰块，分别提供颜色与明暗的比较样本。')
fig,[ax]=new();ax.axhline(0,color='#bdb9ae');ax.axvline(0,color='#bdb9ae');ax.set(xlim=(-60,60),ylim=(-55,55),xticks=[-40,0,40],yticks=[-40,0,40]);labels(ax,'a*：绿 ← → 红','b*：蓝 ← → 黄');ax.scatter([25,-25,10],[20,10,-30],color=[R,G,B],s=95);ax.set_title('固定L*时的a*–b*平面')
save(fig,'lab','先固定明度L*，再看颜色方向：沿a*轴向右偏红、向左偏绿；沿b*轴向上偏黄、向下偏蓝。')
fig,[ax]=new();p=np.array([12,15]);q=np.array([34,33]);ax.plot(*np.array([p,q]).T,color=G,lw=2);ax.scatter([p[0],q[0]],[p[1],q[1]],color=[B,R],s=80,zorder=3);ax.annotate('参考色',p,xytext=(5,6),textcoords='offset points');ax.annotate('测得色',q,xytext=(-22,9),textcoords='offset points');ax.text(17,20,'距离 = ΔE76',rotation=37,color=G);ax.set(xlim=(0,50),ylim=(0,50));labels(ax,'a*','b*');ax.set_title('L*相同时：颜色之间的距离')
save(fig,'delta-e','图中两点的L*相同，绿色线段表示颜色距离：两点越远，ΔE76越大。完整计算同时包含L*、a*和b*三个方向的差异。')
fig,[ax]=new();fig.set_size_inches(5.6,5.1);ax.set(xlim=(0,10),ylim=(0,10));ax.axis('off')
ax.text(5,9.6,'先约定：这次以哪一种白色为基准？',ha='center',fontsize=13,weight='bold')
for left,title,desc in [(.4,'D50 白点','如：D50照明条件下的标准白'),(5.3,'D65 白点','如：D65照明条件下的标准白')]:
    ax.add_patch(Rectangle((left,7.1),4.3,1.65,facecolor='#edece5',edgecolor='#c9cabb'))
    ax.text(left+2.15,8.15,title,ha='center',fontsize=15,color=G);ax.text(left+2.15,7.55,desc,ha='center',fontsize=10)
    ax.annotate('',(5,5.8),(left+2.15,7.0),arrowprops={'arrowstyle':'->','color':G,'lw':1.5})
ax.add_patch(Rectangle((.9,4.2),8.2,1.55,facecolor='#e2e9dc',edgecolor='#aabd9f'))
ax.text(5,5.15,'各自的基准白在Lab中：',ha='center',fontsize=12)
ax.text(5,4.65,'L*=100，a*=0，b*=0',ha='center',fontsize=14,color=G)
ax.text(5,3.5,'本软件先统一基准，再比较颜色',ha='center',fontsize=13,weight='bold')
for left,title,desc in [(.3,'sRGB图像','D65白点'),(3.75,'Lab颜色','D50白点'),(7.2,'色卡参考','D50白点')]:
    ax.add_patch(Rectangle((left,1.25),2.5,1.35,facecolor='#efede6',edgecolor='#cdc8bc'))
    ax.text(left+1.25,2.1,title,ha='center',fontsize=11);ax.text(left+1.25,1.6,desc,ha='center',fontsize=10,color=G)
ax.annotate('',(3.65,1.95),(2.9,1.95),arrowprops={'arrowstyle':'->','color':G});ax.text(3.25,2.85,'色适应',ha='center',fontsize=10)
ax.annotate('',(7.1,1.95),(6.35,1.95),arrowprops={'arrowstyle':'<->','color':G});ax.text(6.7,2.85,'比色',ha='center',fontsize=10)
ax.text(5,.5,'统一到D50后，才用同一把“颜色尺子”比较。',ha='center',fontsize=11,color=G)
save(fig,'reference-white','D50和D65是不同的白色基准；按各自基准计算时，该基准白都对应Lab的(100,0,0)。本软件把图像转换到D50后，再与D50色卡参考比较，使双方使用同一基准。')
fig,[ax]=new();theta=np.linspace(0,2*np.pi,300);ax.plot(35*np.cos(theta),35*np.sin(theta),color='#d5d1c6');ax.axhline(0,color='#d5d1c6');ax.axvline(0,color='#d5d1c6')
for angle,color in [(30,R),(135,G)]:
    p=35*np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))]);ax.plot([0,p[0]],[0,p[1]],color=color,lw=2);ax.scatter(*p,color=color,s=80)
ax.text(0,-48,'长度相同：彩度相同\n方向不同：色相不同',ha='center',fontsize=12);ax.set(xlim=(-52,52),ylim=(-60,52));ax.set_aspect('equal');labels(ax,'a*','b*');ax.set_title('固定L*的颜色平面')
save(fig,'chroma','两条线段长度相同，说明彩度相同；它们指向不同方向，说明色相不同。读彩度看距离，读色相看方向。')

for key,k,title in [('barrel',-.13,'桶形趋势（前向映射示意）'),('pincushion',.13,'枕形趋势（前向映射示意）')]:
    fig,axs=new(2);grid(axs[0]);axs[0].set_title('理想网格');grid(axs[1],k);axs[1].set_title(title,fontsize=11);save(fig,key,('对照左侧直线，右图边缘格线向外鼓起，呈桶形趋势。越靠近边缘，弯曲越明显。' if key=='barrel' else '对照左侧直线，右图边缘格线向中心内收，呈枕形趋势。先看弯曲形态，再讨论畸变大小。'))
fig,[ax]=new();r=np.linspace(0,1,100)
for k,c in [(.15,G),(-.15,B)]:ax.plot(r,k*r**3,color=c,lw=2,label=f'k={k:+.2f}')
ax.axhline(0,color='#c8c4ba');labels(ax,'到中心的归一化距离r','径向位移Δr');ax.legend(fontsize=11);ax.set_title('一个简化模型：Δr = k·r³')
save(fig,'radial','沿图中k=+0.15的曲线读数：r=0.5时，位移约为0.019；r=1时，位移为0.15。到中心的距离变为2倍，位移变为8倍，所以边缘往往比中心变形明显。')
fig,axs=plt.subplots(1,2,figsize=(6.2,3.8),layout='constrained')
fig.set_constrained_layout_pads(h_pad=.15,w_pad=.10)
for ax,d,title,color in zip(axs,[-.1,.1],['桶形示例：−10%','枕形示例：+10%'],[B,G]):
    x=np.linspace(-1,1,250);h=1+d*x*x;y=np.linspace(-(1+d),1+d,250)
    side=1+d*((y/(1+d))**2-1)
    ax.add_patch(Rectangle((-1,-1),2,2,fill=False,ls='--',lw=1,edgecolor='#b6b0a6'))
    ax.plot(x,h,color=color,lw=2.3);ax.plot(x,-h,color=color,lw=2.3)
    ax.plot(side,y,color=color,lw=2.3);ax.plot(-side,y,color=color,lw=2.3)
    for xpos,height,label,offset in [(-1.29,1+d,'A1',-.16),(0,1,'B',.14),(1.29,1+d,'A2',.16)]:
        ax.annotate('',(xpos,height),(xpos,-height),arrowprops={'arrowstyle':'<->','color':R,'lw':1.1})
        if xpos:
            for yy in [-height,height]:ax.plot([np.sign(xpos),xpos],[yy,yy],color=R,lw=.7)
        ax.text(xpos+offset,.0,f'{label}\n{round(height*100)}',ha='center',va='center',fontsize=10,color=R,
                bbox={'facecolor':'#faf8f5','edgecolor':'none','pad':1})
    ax.set(xlim=(-1.7,1.7),ylim=(-1.42,1.42));ax.set_aspect('equal');ax.axis('off');ax.set_title(title,fontsize=12)
fig.supxlabel('虚线：未变形的方框　实线：变形后的方框\nA = (A1 + A2) / 2　　SMIA TV畸变 = (A − B) / B × 100%\n左：(90 − 100) / 100 = −10%　右：(110 − 100) / 100 = +10%',fontsize=10,color=INK)
save(fig,'tv-distortion','读左图：方框边线向外鼓，两侧高度90小于中央高度100，得到−10%；读右图：边线向内收，两侧高度110大于中央高度100，得到+10%。A₁、A₂、B均为上下边线之间的高度，图中数字使用同一长度单位。')
fig,axs=new(2);grid(axs[0],perspective=True);axs[0].set_title('透视：直线仍是直线');grid(axs[1],-.15);axs[1].set_title('径向变形：格线弯曲')
save(fig,'perspective','左图的平行线向远处汇聚，但每条线仍是直的；右图的格线本身弯了。用“直线是否弯曲”先区分这两种几何变化。')

fig,[ax]=new();x=np.linspace(0,1,200);y=x**.6;ax.plot(x,y,color=G,lw=2);ax.scatter([.15,.6],[.15**.6,.6**.6],color=R);labels(ax,'已知相对曝光（示意）','输出像素信号（归一化）');ax.set_title('输入与输出之间的响应关系')
save(fig,'oecf','给定横轴上的输入曝光，向上找到曲线，再向左读出对应像素信号。曲线展示了输入增加时，输出怎样随之变化。')
fig,(ax,tones)=plt.subplots(2,1,figsize=(5.6,6.0),height_ratios=[3.2,2.0],layout='constrained')
exposure=np.linspace(0,10,300);mid=5.0;sample_exposure=5.0
ax.axvline(sample_exposure,color='#bbb6aa',ls='--',lw=1)
for gamma,color in [(.5,W),(1,B),(2,G)]:
    output=(exposure/(exposure+mid))**(1/gamma);sample=(sample_exposure/(sample_exposure+mid))**(1/gamma)
    ax.plot(exposure,output,color=color,lw=2,label=f'Gamma={gamma:g}');ax.scatter([sample_exposure],[sample],color=color,s=36,zorder=3)
    ax.annotate(f'{sample:.2f}',(sample_exposure,sample),xytext=(7,0),textcoords='offset points',color=color,fontsize=11)
ax.set(xlim=(0,10),ylim=(0,1),title='固定其他参数，比较同一输入的输出');labels(ax,'输入曝光E（相对值，教学示例）','输出像素信号（0～1）');ax.legend(loc='upper left',fontsize=10)
tones.set(xlim=(0,3),ylim=(-.4,1.9));tones.axis('off');tones.text(1.5,1.68,'取同一输入E=5，对照输出灰块',ha='center',fontsize=12)
tones.text(1.5,1.38,'假设本次实验目标为Gamma=1（仅作举例）',ha='center',fontsize=10,color=G)
for i,gamma in enumerate([.5,1,2]):
    value=(sample_exposure/(sample_exposure+mid))**(1/gamma)
    tones.add_patch(Rectangle((i+.08,.42),.84,.74,facecolor=(value,)*3,edgecolor='#b7b7ab'))
    tones.text(i+.5,.15,f'Gamma={gamma:g}',ha='center',fontsize=11)
    tones.text(i+.5,-.14,['较目标偏暗','目标示例','较目标偏亮'][i],ha='center',fontsize=11,color=G if i==1 else INK)
save(fig,'gamma','采用本软件模型，固定mid=5：同一输入E=5下，Gamma为0.5、1、2时输出约为0.25、0.50、0.71。若本次实验指定Gamma=1为目标，两侧分别较目标偏暗、偏亮；图中的目标值仅作举例。')
fig,axs=new(2);x=np.linspace(0,1,8);y=.08+.85*x+np.array([0,.02,-.02,.01,0,-.01,.02,0])
for ax,pred,title in zip(axs,[.08+.85*x,.93-.85*x],['较吻合的预测','方向相反的预测']):
    r2=1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2);ax.scatter(x,y,color=B,s=25);ax.plot(x,pred,color=G);ax.set_title(f'{title}\nR²={r2:.3f}',fontsize=12);ax.set(xlim=(0,1),ylim=(0,1));ax.set_xlabel('输入');ax.set_ylabel('输出')
save(fig,'r2','两图的蓝点完全相同。左侧预测线贴近数据，R²接近1；右侧预测方向相反，R²为负，表示比用平均值预测还差。')
fig,[ax]=new()
for i,v in enumerate(np.linspace(.05,.95,11)):ax.add_patch(Rectangle((i,0),1,1,facecolor=(v,v,v),edgecolor='#d8d4c9',lw=.5))
for i in range(1,11):ax.plot([i,i],[-.12,-.02],color=G,lw=1.5)
ax.text(5.5,1.3,'11个灰阶块',ha='center');ax.text(5.5,-.5,'10个相邻边界',ha='center');ax.set(xlim=(-.3,11.3),ylim=(-.8,1.7));ax.axis('off')
save(fig,'gray-steps','数色块得到11块，数它们之间的边界得到10处。相邻两块亮度差达到设定条件时，对应边界才记为可区分跃迁。')
fig,[ax]=new();ax.axvspan(.001,.01,color='#e8e1d9');ax.axvspan(.8,1,color='#e8e1d9');ax.axvspan(.01,.8,color='#e0e8db');ax.set_xscale('log');ax.set(xlim=(.001,1),ylim=(0,1),yticks=[]);ax.text(.003,.5,'噪声\n限制',ha='center');ax.text(.09,.5,'规定条件下\n可区分的信号区间',ha='center');ax.text(.9,.5,'饱\n和',ha='center');ax.set_xlabel('信号幅度（对数尺度，示意）');ax.set_title('测量范围同时受噪声和饱和限制')
save(fig,'dynamic-range','左侧信号太弱，会被噪声淹没；右侧信号太强，输出达到饱和。绿色区域表示在指定判据下可区分的信号范围。')

fig,axs=new(2);swatches(axs[0],['#555555','#999999','#cccccc'],['暗灰','中灰','亮灰']);axs[0].set_title('只变明暗：仍是中性灰',fontsize=11);swatches(axs[1],['#615146','#9d8980','#b8c6cf'],['偏暖','偏暖','偏冷']);axs[1].set_title('带有色调：出现偏色',fontsize=11)
save(fig,'neutral-gray','左侧改变的是灰色的明暗，右侧灰色还带有暖冷色调。观察中性灰时，既要区分亮暗，也要留意是否带色。')
for key,values,title in [('rgb',[120,95,70],'一个像素的三个颜色通道'),('wb-error',[100,125,80],'同一中性参考的通道相对差异')]:
    fig,[ax]=new();ax.bar(['R','G','B'],values,color=[R,G,B],width=.55);ax.set_ylim(0,150);ax.set_title(title);ax.set_ylabel('通道编码值（教学示例）')
    if key=='wb-error':ax.axhline(100,color=W,ls='--',lw=1)
    save(fig,key,('本例R=120、G=95、B=70，三个通道的数值共同决定像素颜色。柱高可以帮助比较各通道的相对关系。' if key=='rgb' else '图中取同一中性区域，R=100、G=125、B=80。对照虚线100，绿色通道偏高、蓝色通道偏低，显示出通道不均衡。'))
fig,[ax]=new();swatches(ax,['#ecd1ab','#e5e3db','#cedbe8'],['约3000 K','约5000 K','约6500 K']);ax.set_title('常见的暖冷观感对照')
save(fig,'cct','从左到右，相关色温由约3000 K升至约6500 K，暖冷观感由偏暖变为偏冷。K是温度单位开尔文，不是亮度单位。')
fig,[ax]=new();x=np.linspace(0,1.5,200);ax.plot(x,np.minimum(x,1),color=G,lw=2.5);ax.axhline(1,color=W,ls='--');ax.axvspan(1,1.5,color='#ede5db',alpha=.6);ax.text(1.25,.56,'不同输入\n同一输出',ha='center');ax.set(ylim=(0,1.2),xlim=(0,1.5));labels(ax,'输入信号（示意）','输出编码值（归一化）');ax.set_title('达到编码上限后的截断')
save(fig,'clipping','曲线前段随输入上升，后段停在输出上限。后段不同输入都被记成同一个值，原本的亮度差异随之丢失。')

fig,[ax]=new()
for y in range(5):
    for x in range(6):ax.add_patch(Rectangle((x,y),1,1,facecolor='#444444' if (x+y)%2 else '#f4f1e8'))
xx,yy=np.meshgrid(np.arange(1,6),np.arange(1,5));ax.scatter(xx,yy,color='#b96d63',s=22,zorder=3);ax.set(xlim=(-.1,6.1),ylim=(-.1,5.1));ax.set_aspect('equal');ax.axis('off');ax.set_title('6×5个方格 → 5×4个内角点')
save(fig,'corners','红点是标定使用的内角点：横向5个、纵向4个，共20个。外面的方格则有6×5个，填写尺寸时要数红点的行列。')
fig,axs=plt.subplots(2,1,figsize=(5.8,7.0),layout='constrained')
fig.set_constrained_layout_pads(h_pad=.12,w_pad=.10)
fig.suptitle('同一个方向的点：x=0.2，y=0.1\n只改变fx、fy，看看像素位置怎样变化',fontsize=12)
cx,cy=320,240;xn,yn=.2,.1
for ax,focal in zip(axs,[500,1000]):
    du,dv=focal*xn,focal*yn;u,v=cx+du,cy+dv
    assert (u,v)==((420,290) if focal==500 else (520,340))
    ax.set(xlim=(0,640),ylim=(480,0),xticks=[0,160,320,480,640],yticks=[0,240,480])
    ax.set_aspect('equal');ax.grid(alpha=.14);ax.set_facecolor('#f0eee8')
    ax.axvline(cx,ls='--',color='#bcb6ab',lw=1);ax.axhline(cy,ls='--',color='#bcb6ab',lw=1)
    ax.scatter([cx],[cy],color=R,s=45,zorder=4);ax.scatter([u],[v],color=G,s=50,zorder=4)
    ax.annotate('',(u,cy),(cx,cy),arrowprops={'arrowstyle':'->','color':B,'lw':1.6})
    ax.annotate('',(u,v),(u,cy),arrowprops={'arrowstyle':'->','color':B,'lw':1.6})
    ax.text((cx+u)/2,cy-23,f'右移{du:g}',ha='center',fontsize=10,color=B)
    ax.text(u+12,(cy+v)/2,f'下移{dv:g}',va='center',fontsize=10,color=B)
    ax.annotate('主点\n(320,240)',(cx,cy),xytext=(-90,-32),textcoords='offset points',fontsize=10,color=R,
                arrowprops={'arrowstyle':'-','color':R,'lw':.8})
    ax.annotate(f'像素点\n({u:g},{v:g})',(u,v),xytext=(-27,-39),textcoords='offset points',fontsize=10,color=G,
                arrowprops={'arrowstyle':'-','color':G,'lw':.8})
    ax.set_title(f'fx = fy = {focal}像素；cx = 320，cy = 240',fontsize=11)
    ax.set_xlabel('横向像素位置u（向右增加）',fontsize=10);ax.set_ylabel('纵向像素位置v（向下增加）',fontsize=10)
fig.supxlabel('理想针孔模型，忽略镜头畸变\nu = fx × x + cx　　v = fy × y + cy',fontsize=11,color=G)
save(fig,'intrinsics','上图：u=500×0.2+320=420，v=500×0.1+240=290。下图只把fx、fy变为2倍，点到主点的横、纵距离也变为2倍，落在(520,340)。红色主点由cx、cy确定，两图中保持不变。箭头上的位移以像素为单位。')
fig,[ax]=new()
for origin,angle,label,color in [((0,0),0,'世界坐标系',B),((2,1),35,'相机坐标系',G)]:
    for a in [angle,angle+90]:
        d=.7*np.array([np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))]);ax.annotate('',np.array(origin)+d,origin,arrowprops={'arrowstyle':'->','color':color,'lw':2})
    ax.text(origin[0]-.2,origin[1]-.35,label,color=color,fontsize=12)
ax.annotate('旋转与平移的关系',(1.9,1.05),(.4,1.6),arrowprops={'arrowstyle':'->','color':W},fontsize=11);ax.set(xlim=(-.5,3.1),ylim=(-.7,2.2));ax.set_aspect('equal');ax.axis('off');ax.set_title('同一点在不同坐标系中有不同坐标')
save(fig,'extrinsics','蓝色和绿色表示两个坐标系。它们的位置差异由平移描述，轴方向差异由旋转描述；外参把同一个点从世界坐标转换到相机坐标。')
fig,[ax]=new();p=np.array([[1,1],[2,2],[3,1.5],[4,2.5]]);q=p+np.array([[.12,.15],[-.15,.12],[.2,-.1],[-.13,-.17]])
ax.scatter(*p.T,color=B,s=50,label='检测位置');ax.scatter(*q.T,color=R,marker='x',s=60,label='模型投影')
for a,b in zip(p,q):ax.plot([a[0],b[0]],[a[1],b[1]],color=W,lw=2)
labels(ax,'图像横坐标（示意）','图像纵坐标（示意）');ax.legend(fontsize=10);ax.set_title('两种位置之间的距离就是残差')
save(fig,'reprojection','蓝点是检测位置，红叉是模型预测位置，连接线表示位置残差。线段越长，该点的重投影误差越大；RMS汇总多个点的误差。')
fig,axs=new(2)
for ax,varied,title in zip(axs,[False,True],['重复近似姿态','不同位置与倾角']):
    board=np.array([[-.5,-.35,0],[.5,-.35,0],[.5,.35,0],[-.5,.35,0]])
    poses=[(0,0,(-.03,-.03,3)),(0,0,(0,0,3)),(0,0,(.03,.03,3))] if not varied else [(25,-30,(-.65,-.4,2.6)),(-30,25,(.65,.4,3.2)),(18,35,(-.25,.5,3.8))]
    for pitch,yaw,translation in poses:
        p,y=np.deg2rad([pitch,yaw]);rx=np.array([[1,0,0],[0,np.cos(p),-np.sin(p)],[0,np.sin(p),np.cos(p)]]);ry=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]])
        xyz=board@(ry@rx).T+np.array(translation);uv=1.5*xyz[:,:2]/xyz[:,2:]
        ax.add_patch(Polygon(uv,closed=True,fill=False,edgecolor=G,lw=1.6))
    ax.set(xlim=(-.8,.8),ylim=(-.65,.65));ax.set_aspect('equal');ax.axis('off');ax.set_title(title,fontsize=12)
save(fig,'pose-coverage','左图多次拍摄的姿态近似，新增信息较少；右图改变了板面倾角、距离和位置，投影外形也随之变化，可提供更多独立约束。')

path=ROOT/'dashboard/data/learning.json';data=json.loads(path.read_text(encoding='utf-8'))
self_explanatory={'frequency','lab','chroma','barrel','pincushion','perspective','reference-white','neutral-gray','cct','clipping'}
for module in data['modules']:
    for term in module['terms']:
        key=term['id'];assert key in captions,key
        if key=='intrinsics':
            term['definition']='相机内参用来描述：相机前方的点，怎样映射到照片的像素位置。最常用的四个参数是fx、fy、cx、cy。\n\nfx、fy：分别是横向、纵向以像素为单位的焦距，控制点相对主点的距离如何缩放。保持点的方向不变，fx或fy越大，对应方向的像素距离越大。\n\ncx、cy：主点在照片中的横、纵坐标。主点是光轴与理想成像平面的交点，通常靠近图像中心。\n\n忽略畸变时：\nu = fx × x + cx\nv = fy × y + cy\n\nu、v是照片中的像素坐标；x=Xc/Zc、y=Yc/Zc是用深度归一化后的相机坐标，表示点相对光轴的方向。图中的例子把“缩放”和“定位”分开画出来。'
            term['example']='保持归一化方向x=0.2、y=0.1及主点(320,240)不变：fx=fy=500像素时，点落在(420,290)；fx=fy=1000像素时，点落在(520,340)。'
            term['note']='图示采用无倾斜项、忽略镜头畸变的理想针孔模型，Xc、Yc、Zc是相机坐标且Zc>0。fx、fy以像素为单位，不是毫米焦距；主点不一定等于图像中心。图中相同的fx和fy只是示例。改变图像分辨率或裁剪后，应相应更新内参。'
        if key=='neutral-gray':
            term['definition']='中性灰，就是只有明暗变化、不带明显红、绿、蓝等色调的灰色。“中性”说的是不偏色；暗灰、中灰、亮灰都可以是中性灰，不是只有中间亮度的灰才算。\n\n为什么用它测白平衡？因为我们事先知道标准灰卡应当呈现中性色。如果拍出来的灰卡发黄、发蓝或发绿，就能发现这块区域存在偏色，再检查光源、白平衡设置等因素。\n\n怎么看数值？在完成颜色处理的sRGB图像中，中性灰的R、G、B通常应接近。例如(128,128,128)是中性灰；同样取三个通道，(100,125,80)则呈偏绿的色调。\n\n实际测量要选已知中性的灰卡或色卡灰块，并避开过曝、过暗与反光区域。'
            term['example']='在sRGB图像中，(80,80,80)、(128,128,128)、(200,200,200)分别是不同明暗的中性灰；已知中性灰块若测得(100,125,80)，说明记录出现偏绿。'
            term['note']='中性灰指相对约定白点的中性色，不等于固定亮度或18%反射率。R≈G≈B适用于完成颜色处理的sRGB等约定编码，不能直接作为相机RAW通道的判据。灰卡偏色可能来自光源、白平衡、色彩处理或局部反光；随意挑一块看似灰色的物体，无法保证它本身中性。'
            term['sources']=[{'title':'X-Rite · 用中性灰块检查白平衡','url':'https://www.xrite.com/-/media/xrite/files/manuals_and_userguides/c/o/colorcheckerpassport_user_manual_en.pdf'},{'title':'Imatest · 色卡与白平衡分析','url':'https://docs.imatest.com/docs/colorcheck'}]
        if key=='tv-distortion':
            term['definition']='TV畸变用一个百分比，描述原本规则的方框成像后弯曲了多少。本软件采用SMIA TV定义：比较方框两侧与中央的高度差。\n\nA₁、A₂：左侧、右侧的上下边线间距；B：中央的上下边线间距。先取两侧平均高度A，再计算：\n\nA = (A₁ + A₂) / 2\nSMIA TV畸变 = (A − B) / B × 100%\n\n在这种定义下，典型桶形为负值，典型枕形为正值；同一测量定义和视场下，数值越接近0，表示这种高度差越小。本软件由拟合的畸变模型估计该指标。'
            term['example']='SMIA TV示例：中央高度B=100，两侧高度均为90，则A=90，TV=(90−100)/100×100%=−10%；两侧高度均为110时，TV=+10%。'
            term['note']='本卡采用SMIA TV定义，A与B都表示上下边线之间的全高度。传统TV定义的数值与SMIA口径有差异，比较时要使用相同定义和视场。图中用对称方框作几何教学示意，不是相机实测结果；复杂的波浪形畸变还需要结合网格和拟合图判断。'
            term['sources']=[{'title':'Imatest · SMIA TV畸变的定义与计算','url':'https://docs.imatest.com/24.1/distortion'}]
        if key=='mtf':
            term['definition']='MTF（调制传递函数）表示：某种粗细的明暗细节经过成像后，还保留多少对比度。\n\n对同一空间频率f的正弦明暗条纹：\nMTF(f) = C_out(f) / C_in(f)\n对比度C = (I_max − I_min) / (I_max + I_min)\n\nC_in是成像前的条纹对比度，C_out是成像后的条纹对比度；I_max和I_min分别是条纹最亮、最暗处的亮度，应在线性亮度尺度下计算。f是空间频率，表示条纹有多密。\n\n例如，某一频率下，成像前对比度为0.8，成像后为0.4，则MTF=0.4/0.8=0.5，表示这类细节保留了50%的对比度。换一种条纹粗细再计算，就得到曲线上的另一个点。'
            term['example']='同一空间频率的正弦条纹，成像前亮暗值为0.9和0.1，对比度为0.8；成像后为0.7和0.3，对比度为0.4，所以MTF=0.5。'
            term['note']='正弦条纹对比度比用于直观理解MTF，需在线性化亮度及匹配输入输出尺度下计算。斜边法的基本关系为LSF(x)=dESF(x)/dx，MTF(f)=|F{LSF}(f)|/|F{LSF}(0)|，F表示傅里叶变换，分母是零频幅值。本程序还包含加窗、差分响应修正和可选的平滑等处理。数字相机的非线性处理会使测得SFR依赖测试条件，不能直接取任意照片的最亮和最暗像素相除来计算MTF。'
            term['sources']=[{'title':'Imatest · MTF与斜边法','url':'https://www.imatest.com/imaging/sharpness/'},{'title':'Imatest · 正弦条纹对比度公式','url':'https://www.imatest.com/imaging/validating_slanted_edge/'}]
        if key=='slanted-edge':
            term['definition']='斜边是一条相对图像的水平或竖直方向略微倾斜的明暗交界线。例如，把一张左黑右白的测试卡稍微转一点再拍，照片中间的黑白分界线就会略微倾斜，这条线就是清晰度测试中说的“斜边”。\n\n拍摄斜边，是为了观察成像后亮度从暗到亮的过渡：模糊会把原本锐利的交界扩散成一段灰色过渡，软件分析这段亮度变化，计算MTF来评价清晰度。让边缘略微倾斜，还能使不同行像素在不同位置经过交界；综合这些错开的采样，可以更精细地估计亮度过渡，提高测量的稳定性。'
            term['example']='左黑右白的测试卡稍微转动后，黑白交界线相对照片竖直方向倾斜约5°，就是一个斜边示例。'
            term['note']='应选择平直、明暗可区分、没有截断或遮挡的边缘。倾角是相对图像像素行列而言；图中5°为常见示例，斜边法汇集跨行错开的采样来估计边缘响应，不等于增加相机真实像素数。'
        if key=='radial':
            term['definition']='径向畸变系数控制图像中的点沿着“中心到该点”的方向移动多少。用一个单参数正向模型（理想位置→畸变位置）来看：\n\nr_d = r(1 + kr²)\nΔr = r_d − r = kr³\n\nr：理想位置到中心的归一化距离；r_d：畸变位置到中心的归一化距离；Δr：径向位移；k：径向畸变系数。\n\n在这个模型中，k>0使点向外移，k<0使点向中心移；同一r处，|k|越大，位移越大。更完整的模型还会加入高阶项：r_d = r(1 + k₁r² + k₂r⁴ + …)。图中只保留第一项，即k=k₁。'
            term['example']='单参数正向模型r_d=r(1+kr²)，Δr=kr³。取k=0.15：r=0.5时Δr=0.01875；r=1时Δr=0.15。'
            term['note']='本卡片公式是从理想位置到畸变位置的正向模型。本软件网格测量使用从畸变位置到校正位置的模型，坐标归一化也有约定，因此不能直接把这里k的正负含义套到测量输出的k1上。比较系数前要核对映射方向、中心和归一化尺度。'
        if key=='gamma':
            term['definition']='含义：Gamma是灰阶测试中描述“曝光变化如何变成图像明暗变化”的参数。它由灰阶块的亮度响应拟合得到，用来观察暗部和中间灰调如何被提亮或压暗。\n\n怎么看：在本软件模型中，固定其他参数，同一曝光下Gamma较大，输出像素值较高（更亮）；Gamma较小，输出像素值较低（更暗）。\n\n怎么评价：先确认拟合可信，再与相同定义、条件下的目标响应比较。不是越大越好，也不能统一要求等于2.2。'
            term['example']='固定另一个模型参数mid=5，同一输入E=5时，Gamma=0.5、1、2的输出约为0.25、0.50、0.71，直观展示响应差异；这些数字为教学示例。'
            term['note']='评价Gamma需要先核对拟合R²、参数边界和真实曝光参考，再对照匹配模型的目标响应。若mid等其他参数也变化，不能只按Gamma大小判断明暗或相机质量。'
        if key=='reference-white':
            term['definition']='参考白点回答的是：这次色彩计算把什么颜色算白？它是一份事先约定的白色基准，其他颜色相对它来描述明暗与偏色。\n\n例如，D50与D65是两种常见白色基准。以某白点为基准计算Lab时，这份基准白对应L*=100、a*=0、b*=0。它不是在图片里寻找最亮的像素。\n\n本软件先把sRGB图像从D65转换到D50，再与D50条件下的色卡参考值比较，让双方使用同一基准。'
            term['sources']=[{'title':'W3C · Lab与参考白点','url':'https://www.w3.org/TR/css-color-4/#lab-colors'}]
        if key=='frequency':
            term['definition']='空间频率表示图像中的明暗细节有多密：在一定距离内，亮暗图案重复了多少次。一次“亮→暗→亮”算1个周期；这里按距离计数，不是按时间计数。\n\n例如，同样12个像素宽度内，重复2次是2/12≈0.167周期/像素；重复4次是4/12≈0.333周期/像素。数值越高，条纹越细、细节越密。\n\n在清晰度测量中，空间频率告诉你正在考察多细的结构；MTF则告诉你，这种细节经过成像后还保留多少对比度。'
            term['example']='相同12像素宽度内的2个与4个周期，分别对应约0.167与0.333 cycles/pixel；一个周期也称一对明暗线，即1线对。'
            term['note']='空间频率描述细节尺度，不是相机质量评分。读取数值要同时看单位；cycles/pixel与lp/mm换算需要有效成像尺度。'
        term['visual']={'src':'/photo/learning/'+key+'.png','alt':term['name']+'的教学图解。'+captions[key],'caption':'' if key in self_explanatory else captions[key]}
path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('Generated',len(captions),'teaching figures')
