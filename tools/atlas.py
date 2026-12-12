"""Rebuild the main-course diagrams from the worked examples, without a GUI."""
from html import escape
from pathlib import Path
from learn import Card, INK, GRID, WHITE, TEAL, SEA, MINT, PEACH, FIRE, MUTED, ORANGE
import w08

BLUE, ICE = '#235a8a', '#dfedfa'


class Diagram(Card):
    def __init__(self, key, title, subtitle):
        self.key = key
        self.svg = [f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="640" viewBox="0 0 1200 640" role="img" aria-labelledby="ti de">
<title id="ti">{escape(title)}</title><desc id="de">{escape(subtitle)}</desc>
<g font-family="Arial,Noto Sans CJK SC,Microsoft YaHei,PingFang SC,sans-serif" stroke-linejoin="round">"""]
        self.box(0, 0, 1200, 640, '#f7faf7', 0)
        self.box(36, 35, 10, 40, ORANGE, 3)
        self.text(65, 69, title, 40, INK, 700)
        self.text(1158, 64, 'AI INFRA    /    '+key, 23, TEAL, 700, 'end')
        self.text(40, 121, subtitle, 27, MUTED)
        self.box(35, 149, 1130, 404, WHITE, 18, GRID)

    def link(self, x, y, x2, y2, c=TEAL):
        self.path(f'M{x} {y} L{x2} {y2}', c, 4)
        if x == x2:
            self.path(f'M{x2-7} {y2-10}l7 10 7-10', c, 4)
        else:
            self.path(f'M{x2-10} {y2-7}l10 7-10 7', c, 4)

    def save(self, message):
        self.text(42, 609, message, 29, SEA, 700)
        self.svg.append('</g></svg>')
        target = Path(__file__).resolve().parents[1] / 'assets' / ('system-'+self.key+'.svg')
        target.write_text('\n'.join(self.svg)+'\n', encoding='utf-8')


def decoder():
    p = Diagram('00','为什么箭头后面能写对字母？','两个输入的最后一个符号都是箭头。要给出不同答案，信息必须先从字母流过来。')
    for i, (letter, prob, c, bg) in enumerate([('A','99.73%',TEAL,MINT),('B','99.84%',BLUE,ICE)]):
        x = 85+i*555
        p.label(x, 188, 132, 67, letter, bg, c)
        p.label(x+277, 188, 132, 67, '→', PEACH, FIRE)
        p.path(f'M{x+66} 255v40h277', c, 4)
        p.link(x+343,255,x+343,334,c)
        p.label(x, 334, 409, 65, '注意力汇合两处信息', c, WHITE, 29)
        p.link(x+205,399,x+205,439,c)
        p.label(x,439,409,67, f'预测 {letter}     {prob}',bg,c,31)
    p.path('M600 180V522',GRID,3)
    p.save('第 50 步  ·  只看当前位置时，两例都给 A 约 49.35%，给 B 约 50.63%。')


def memory():
    p=Diagram('01a','同一块数据，能在哪里被再次使用？','以带 HBM 的 GPU 为例。寄存器属于线程，共享内存由线程块协作管理，L2 由多个 SM 共用。')
    p.label(70,194,220,314,'HBM',SEA,WHITE,40)
    p.label(357,194,165,314,'L2',MINT,TEAL,38)
    p.link(292,355,354,355)
    for i in range(2):
        y=183+i*185
        p.link(526,y+76,608,y+76)
        p.box(612,y,505,156,ICE,12)
        p.text(636,y+44,f'SM {i}    ·    片上资源',26,BLUE,700)
        p.label(632,y+66,220,65,'共享内存',WHITE,BLUE,28)
        p.label(897,y+66,195,65,'寄存器',WHITE,BLUE,28)
        p.link(854,y+99,894,y+99,BLUE)
    p.save('示意一条协作加载路径。普通加载也能进寄存器，实际路径还受缓存和指令影响。')


def roof():
    p=Diagram('01b','Roofline 的转折点怎样读？','横轴是每搬一个字节能做的浮点操作，纵轴是吞吐上界。带宽 2 TB/s，峰值 300 TFLOP/s。')
    x0,y0=145,471
    for y in (0,100,200,300):
        p.path(f'M145 {y0-y*.86}H1100',GRID,2)
        p.text(124,y0-y*.86+9,y,24,MUTED,500,'end')
    for x in range(0,301,50):
        p.center(x0+x*3.1,509,x,24,MUTED)
    p.path('M145 182V471H1100',INK,3)
    p.text(159,185,'TFLOP/s',22,MUTED)
    p.text(1094,539,'FLOP/B',23,MUTED,500,'end')
    p.path('M145 471L610 213',TEAL,8)
    p.path('M610 213H1075',BLUE,8)
    p.path('M610 218V471',FIRE,3,dash='6 8')
    p.dot(610,213,10,ORANGE)
    p.label(183,246,254,57,'带宽限制',MINT,TEAL,29)
    p.label(743,245,272,57,'算力限制',ICE,BLUE,29)
    p.text(640,428,'交点  150 FLOP/B',29,FIRE,700)
    p.save('M 从 161 增到 162，强度从 149.266 升至 150.125。越过交点仍需实测。')


def parallel():
    p=Diagram('02','分开的是通道、层，还是专家？','两条泳道表示两张卡。横向是依赖顺序，块宽不表示实际耗时。每组只画一次前向。')
    rows=[('TP','切通道','部分和 0','部分和 1','组内求和','完整输出','完整输出'),
          ('PP','切层','前半层 · 批 1','等待输入','发激活','前半层 · 批 2','后半层 · 批 1'),
          ('EP','切专家','按路由派发','按路由派发','跨卡交换','专家 0','专家 1')]
    for i,(tag,note,a,b,c,d,e) in enumerate(rows):
        y=174+125*i
        p.text(75,y+41,tag,35,INK,700)
        p.text(75,y+82,note,25,MUTED)
        for k,(left,right) in enumerate(((a,d),(b,e))):
            yy=y+53*k
            p.text(206,yy+33,'卡 '+str(k),25,MUTED)
            p.label(282,yy,260,46,left,MINT if '等' not in left else '#eceeee',SEA,24)
            p.label(844,yy,270,46,right,ICE,BLUE,24)
        p.link(548,y+48,583,y+48)
        p.label(590,y,205,99,c,PEACH,FIRE,26)
        p.link(802,y+48,838,y+48)
    p.save('TP 等部分和，PP 等上游激活，EP 还需把专家输出送回原位置再合并。')


def placement():
    p=Diagram('03','只比较暴露在计算之后的通信','图从本步最后 6 ms 的计算开始。TP 在此之前已完成，其耗时还要单独加回。')
    for i,(name,dp) in enumerate([('DP 跨机',12.88),('DP 同机',.81)]):
        y=195+i*159
        p.text(69,y+73,name,29,INK,700)
        p.label(290,y,360,54,'剩余计算   6.00 ms',MINT,SEA,27)
        p.box(290,y+62,min(6,dp)*60,49,BLUE,5)
        if dp>6:
            p.label(650,y+62,(dp-6)*60,49,'额外等待   6.88 ms',PEACH,FIRE,25)
            p.center(470,y+95,'已经重叠',25,WHITE)
        else:
            p.text(360,y+97,'0.81 ms，全部重叠',26,BLUE,600)
    p.path('M650 170V487',FIRE,3,dash='7 7')
    for x,label in [(290,'−6 ms'),(650,'0'),(1063,'+6.88 ms')]:
        p.center(x,525,label,26,MUTED)
    p.save('把重叠窗口降至 4.84 ms，TP 同机和 DP 同机的整步时间都变成 38.64 ms。')


def paging():
    p=Diagram('04','两个页表怎样指向同一份 KV？','每页 4 个位置。两个请求的前 10 个 token 相同，只共享完整的前两页。')
    for x,name,seq in [(70,'请求 A',[0,1,2,3]),(664,'请求 B',[0,1,4,5])]:
        p.text(x,198,name+'   /   逻辑页',26,INK,700)
        for i,idx in enumerate(seq):
            xx=x+112*i
            p.label(xx,219,96,55,f'页 {i}',MINT if i<2 else PEACH,SEA if i<2 else FIRE,25)
            end=161+174*idx
            p.path(f'M{xx+48} 275C{xx+48} 344 {end} 337 {end} 411',TEAL if idx<2 else FIRE,4)
    for i,count in enumerate([2,2,1,1,1,1]):
        x=86+174*i
        p.label(x,411,150,55,f'物理 {i}',TEAL if i<2 else FIRE,WHITE,25)
        p.center(x+75,512,f'引用 × {count}',26,MUTED)
    p.save('A 退出后，页 0、1 仍被 B 引用。此时能归还的是物理页 2、3。')


def axes(p,x,y,w,h):
    for t in range(5):
        yy=y-t*h/4
        p.path(f'M{x} {yy}h{w}',GRID,2)
        p.text(x-18,yy+8,f'{t/4:g}',22,MUTED,500,'end')
    p.path(f'M{x} {y-h}V{y}h{w}',INK,3)


def gptq():
    p=Diagram('05','同一次补偿，换一批输入为什么会变差？','固定第一项误差 −0.49，改变第二项误差 t。两列输入均值为 0、均方为 1，不加阻尼。')
    axes(p,134,477,625,267)
    p.text(134,189,'输出均方误差',24,INK)
    for j in range(-2,3):
        p.center(446.5+j*125,514,f'{j*.2:.1f}',23,MUTED)
    p.text(751,514,'t',26,INK)
    for i,(rho,col) in enumerate([(.8,TEAL),(-.8,FIRE)]):
        def pos(t):
            return 446.5+t*625,477-267*(.49**2+t*t-2*rho*.49*t)
        p.path('M'+' L'.join('%.2f %.2f'%pos(i/100) for i in range(-50,51)),col,5)
        x,y=pos(.49*rho)
        p.dot(x,y,9,col)
        p.text(800,250+127*i,f'相关系数  {rho:+.1f}',27,col,700)
        p.text(800,299+127*i,f'最优 t = {.49*rho:+.3f}',25,INK)
    p.save('误差项会相互抵消，也会叠加。校准时向右移，负相关的测试集可能更差。')


def advantage():
    p=Diagram('06','六个有效位置，谁对更新贡献更大？','短回答 2 个词，长回答 4 个词。矩形面积代表一个位置在平均损失中所占的份额。')
    for i,(name,count) in enumerate([('按回答平均',3),('按词元平均',2)]):
        y=220+i*168
        p.text(69,y+48,name,28,INK,700)
        p.center(304+count*65,y-18,'短回答',24,TEAL)
        p.center(304+(count+6)*65,y-18,'长回答',24,FIRE)
        for j in range(6):
            w=130*count/2 if j<2 else 130*(6-count)/4
            x=304+(j*w if j<2 else 130*count+(j-2)*w)
            text=('1/4' if j<2 else '1/8') if not i else '1/6'
            p.label(x,y,w-4,75,text,MINT if j<2 else PEACH,SEA if j<2 else FIRE,28)
        p.text(304,y+113,'共享梯度   −0.044194' if not i else '共享梯度   0',24,MUTED)
    p.save('先看每个位置乘了多少，再检查所有经过同一个权重的梯度怎样相加。')


def lsh():
    p=Diagram('07','同样是 24 个签名，分几段才合适？','纵轴是进入候选集的概率。假定各签名独立，任意一段完全相同就进入复核。')
    axes(p,142,467,625,277)
    p.path('M610.75 190V467',MUTED,2,dash='5 5')
    for i,(b,r,col) in enumerate([(12,2,TEAL),(6,4,BLUE),(3,8,FIRE)]):
        def chance(s):
            return 1-(1-s**r)**b
        p.path('M'+' L'.join(f'{142+6.25*j} {467-277*chance(j/100):.2f}' for j in range(101)),col,5)
        p.dot(610.75,467-277*chance(.75),8,col)
        p.text(810,218+i*104,f'{b} 段 × {r} 项',27,col,700)
        p.text(810,256+i*104,f's = 0.75     {chance(.75):.4%}',24,INK)
    for i in range(5):
        p.center(142+i*625/4,506,f'{i/4:g}',23,MUTED)
    p.center(451,541,'Jaccard 相似度 s',23,MUTED)
    p.save('分段越多，召回通常越高，低相似度文档进复核队列的机会也会上升。')


def schedule():
    p=Diagram('08','连续批处理里，空出的槽给谁？','输入分别为 128、256、128，各输出两个词元。两槽每轮最多预填 128 个词元。')
    req=[w08.Request(i,0,n,2) for i,n in enumerate([128,256,128])]
    a,b,c=w08.replay(req,2,128)
    edges=[0,*a.tokens,b.tokens[0],b.tokens[1],c.tokens[-1]]
    assert c.start==a.tokens[1] and c.tokens[0]==b.tokens[1]
    unit=902/edges[-1]
    for t in edges:
        x=201+t*unit
        p.path(f'M{x} 192V468',GRID,2)
        p.center(x,508,f'{t:.2f}',23,MUTED)
    for j,events in enumerate([['输入','解码','','',''],['等待','输入','输入','解码',''],['排队','排队','等待','输入','解码']]):
        y=209+j*87
        p.text(75,y+46,'请求 '+'ABC'[j],28,INK,700)
        for i,name in enumerate(events):
            if not name:
                continue
            bg,fg={'输入':(MINT,SEA),'解码':(ICE,BLUE),'等待':(PEACH,FIRE),'排队':('#eceeee',MUTED)}[name]
            p.label(204+edges[i]*unit,y,(edges[i+1]-edges[i])*unit-6,68,name,bg,fg,26)
    p.text(1097,539,'模拟时间  /  ms',23,MUTED,500,'end')
    p.save('8.06 ms 时 C 已补进 A 的槽，但 B 用完本轮预算。入槽和开始读输入是两个时刻。')


if __name__ == '__main__':
    for draw in [decoder,memory,roof,parallel,placement,paging,gptq,advantage,lsh,schedule]:
        draw()
