"""Rebuild the annotated technical plates from the checked-in reference runs."""
from pathlib import Path
from html import escape
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"
ink, muted, teal, orange, blue = "#112f39", "#466472", "#037c72", "#ba4919", "#3f5899"
light, pale, mint, amber, sky = "#e1e9eb", "#eff4f4", "#dcf3ed", "#ffe6cf", "#e2eafa"
white = "#ffffff"


def read(name):
    return json.loads((ROOT / "results" / (name+".json")).read_text(encoding="utf-8"))


class Plate:
    def __init__(self, n, topic, title, subtitle):
        self.name = f"plate-{n:02d}"
        self.parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="744" viewBox="0 0 1280 744" role="img" aria-labelledby="title desc">
<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}</desc>
<defs>
<linearGradient id="nav"><stop stop-color="#092836"/><stop offset="1" stop-color="#084a4b"/></linearGradient>
<pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse"><circle cx="4" cy="4" r="1.25" fill="#61a698" opacity=".55"/></pattern>
</defs>
<rect width="1280" height="744" fill="#fafcfb"/>
<rect width="1280" height="153" fill="url(#nav)"/><rect x="840" width="440" height="153" fill="url(#grid)"/>
<g font-family="Arial, Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif">''']
        self.text(45, 42, f"{n:02}    /    {topic}", 20, "#82e0c9", 700)
        self.text(43, 110, title, 44, white, 700)
        for j in range(6):
            x = 1150 + (j%3)*30 + (j//3)*(-30)
            y = 62 + 14*(j%3) + (j//3)*14
            self.add(f'<path d="M{x} {y}l27 -12 27 12 -27 12Z" fill="{["#77d7bf","#efb371","#78d9c4"][j%3]}" opacity="{1-j//3*.25}"/>')
        self.text(46, 199, subtitle, 24, muted)

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=23, color=ink, weight=400, anchor="start"):
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def box(self, x, y, w, h, color, r=9):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    def dot(self, x, y, r, color):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def line(self, x, y, xx, yy, color=light, width=2, dash="none"):
        self.add(f'<path d="M{x} {y} L{xx} {yy}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}" stroke-linecap="round"/>')

    def footer(self, takeaway, source):
        self.box(40,648,1200,66,"#e1f1ec",12)
        self.box(40,648,7,66,teal,3)
        self.text(68,690,takeaway,23,ink,700)
        self.text(1214,689,source,19,teal,700,"end")
        (OUT / (self.name+".svg")).write_text("\n".join(self.parts)+"\n</g></svg>\n", encoding="utf-8")


def attention():
    d=read('attention')['cases'][0]
    p=Plate(1,'KERNELS    /    ATTENTION','分块节省了空间，为什么还会变慢？','因果预填充 · 513 个位置 · 每块 64 个位置 · 2 个头 · CPU 单线程 FP32')
    p.text(49,263,'01    查询块 × 键块',24,ink,700)
    for i in range(9):
        for j in range(9):
            x=57+35*j
            y=288+35*i
            p.box(x,y,30,30,light if j>i else (orange if i==8 or j==8 else (teal if j==i else '#65bcae')),4)
            if j==i:
                p.add(f'<path d="M{x+2} {y+2}h26v26Z" fill="#fff" opacity=".55"/>')
    p.text(400,327,'右上跳过',21,muted)
    p.text(400,398,'对角线',21,teal,700)
    p.text(400,427,'逐元素遮罩',21,teal)
    p.text(400,548,'尾块只有',21,orange)
    p.text(400,579,'1 行查询',21,orange,700)
    p.line(546,250,546,610)
    p.text(591,263,'02    单次耗时中位数  /  毫秒',24,ink,700)
    for i,(k,label) in enumerate([('materialize','完整展开'),('online','在线分块'),('sdpa','SDPA')]):
        v=d['methods'][k]
        y=321+92*i
        p.text(590,y+8,label,23,ink,600)
        p.box(718,y-15,400,30,pale,4)
        p.box(718,y-15,v['median_us']/10,30,[blue,orange,teal][i],4)
        p.text(1216,y+8,f"{v['median_us']/1000:.2f}",25,ink,700,'end')
        p.line(718+v['q1_us']/10,y+25,718+v['q3_us']/10,y+25,ink,5)
    p.text(594,596,'31 轮交错计时。黑线是第 25 至 75 百分位。',22,muted)
    p.footer('每个非灰色块表示一次分块处理。手写循环引入了更多小算子和调度开销。','attention.json')


def restart():
    data=read('restart')['cases']
    p=Plate(2,'DISTRIBUTED    /    CHECKPOINT','第 4 步损失相同，训练就恢复了吗？','双进程 Gloo · 第 3 步落盘 · 在新进程中恢复第 4 至 8 步 · 格内数字是首次偏离的训练步')
    cols=['first_ids','pre_rng','mean_loss','adam','weights']
    for j,key in enumerate(['样本编号','随机状态','平均损失','Adam 状态','更新后权重']):
        p.text(362+j*190,274,key,22,ink,700,'middle')
    for i,(k,tag) in enumerate([('complete','完整恢复'),('missing_rng','缺随机状态'),('missing_cursor','缺数据游标'),('missing_optimizer','缺优化器状态')]):
        p.text(50,338+i*73,tag,24,ink,600)
        for j,col in enumerate(cols):
            step=data[k]['first_difference'][col]
            x=276+j*190
            y=296+i*73
            p.box(x,y,172,59,{None:mint,4:amber,5:sky}[step])
            p.text(x+86,y+39,('第 '+str(step)+' 步') if step else '一致',23,{None:teal,4:orange,5:blue}[step],700,'middle')
    p.text(52,615,'末行从右向左读。第 4 步更新改变了参数，第 5 步前向才用上这份参数。',23,muted)
    p.footer('排查顺序：先对齐样本和随机状态，再比优化器与权重摘要，最后看损失曲线。','restart.json')


def cluster():
    data=read('cluster')['witness']
    p=Plate(3,'SCHEDULING    /    GANG','两张卡都没闲着，双卡任务却进不去','单节点双卡 · 大任务在 t = 1 到达，必须同时获得两张卡 · 后续还有 5 个单卡作业')
    X=lambda t:200+t*43
    for t in range(0,25,2):
        p.text(X(t),257,t,20,muted,400,'middle')
        p.line(X(t),274,X(t),600,light,1)
    for i,idx in enumerate([1,2]):
        d=data[idx]
        y=295+i*174
        p.text(49,y+32,['贪心回填','预约保护'][i],23,ink,700)
        p.text(49,y+73,f"t = {d['gang_start']} 启动",20,orange if i==0 else teal,600)
        for c in range(2):
            p.box(X(0),y+51*c,43*24,45,pale,4)
        for run in d['runs']:
            job=run['job']
            for card in run['devices']:
                u=X(run['start'])
                v=y+51*card
                p.box(u,v,43*(run['end']-run['start'])-2,45,teal if job==1 else (blue if job==0 else '#f0b77b'),5)
                p.text(u+85,v+30,'双卡任务' if job==1 else ('在跑' if not job else '小任务 '+str(job-1)),21,white if job<2 else ink,700,'middle')
        p.line(X(1),y-10,X(1),y+102,ink,2,'5 5')
        p.text(49,y+131,'GPU 0 在上，GPU 1 在下。虚线标出双卡任务的到达时刻。' if i==0 else '预约允许短任务填空，前提是它不会推迟队首作业。',20,muted)
    p.footer('在这个反例里，后续小作业增至 30 个时，贪心策略要等到 t = 93 才能凑齐两张卡。','cluster.json')


def pages():
    p=Plate(4,'INFERENCE    /    KV CACHE','两条 13 token 的请求，只用了 6 个物理页','每页容纳 4 个 token · 两条请求前 10 个 token 相同 · 只共享完整的连续前缀页')
    p.text(54,265,'逻辑页表',25,ink,700)
    p.text(550,265,'物理 KV 页池',25,ink,700)
    p.text(1216,265,'每格一个位置',20,muted,400,'end')
    for i,ids in enumerate([[0,1,2,3],[0,1,4,5]]):
        y=338+124*i
        p.text(54,y+6,'AB'[i],28,ink,700)
        for j,q in enumerate(ids):
            x=106+j*93
            p.box(x,y-34,80,66,teal if q<2 else [blue,orange][i],8)
            p.text(x+40,y+9,'P'+str(q),25,white,700,'middle')
        for j,r in enumerate(['0–3','4–7','8–11','12']):
            p.text(146+j*93,y+68,r,20,muted,500,'middle')
    p.line(503,260,503,604)
    for i in range(6):
        x=546+i%3*229
        y=302+i//3*143
        c=teal if i<2 else (blue if i<4 else orange)
        p.text(x,y+17,'P'+str(i),23,c,700)
        p.text(x+53,y+17,'共享 × 2' if i<2 else ('A 独占' if i<4 else 'B 独占'),20,muted)
        for j in range(4):
            empty=i in [3,5] and j>0
            p.box(x+48*j,y+37,42,49,light if empty else c,5)
            if not empty:p.text(x+48*j+21,y+69,(i if i<4 else i-2)*4+j,20,white,700,'middle')
    p.text(53,613,'灰格是尾部空位。位置 8 和 9 的内容相同，但与不同的后缀共用一页，因此各存一份。',22,muted)
    p.footer('A 退出时回收 P2、P3。P0、P1 的引用计数从 2 变为 1，B 仍可继续使用。','w04.py')



def ptq():
    data=read('ptq')['summary']
    p=Plate(5,'COMPRESSION    /    PTQ','更小的权重，代价落在哪些样本上？','手写数字分类 · 同一批 400 张测试图 · 每种方法 5 次训练结果配对 · 字节数含偏置与元数据')
    p.text(48,264,'编码',24,ink,700)
    p.text(265,264,'传输体积  /  B',24,ink,700)
    p.text(805,264,'准确率',24,ink,700,'middle')
    p.text(1090,264,'相对 FP32 的百分点变化',22,ink,700,'middle')
    p.line(1112,285,1112,565,muted,2,'4 6')
    for i,((key,v),name) in enumerate(zip(data.items(),['FP32','W8 逐行','W4 整张量','W4 逐行','W4 逐行校准'])):
        y=311+57*i
        col=[blue,muted,orange,orange,teal][i]
        p.text(47,y+8,name,23,col,700)
        p.box(262,y-11,335*v['bytes']/19252,23,col,4)
        p.text(710,y+8,f"{v['bytes']:,}",22,ink,600,'end')
        p.text(805,y+8,f"{v['accuracy_pct']:.2f}%",22,col,700,'middle')
        lo,hi=v['delta_ci95_pp']
        p.line(1112+lo*117,y,1112+hi*117,y,col,4)
        p.dot(1112+v['delta_pp']*117,y,9,col)
    for x in [-1.5,-1,-.5,0,.5]:
        p.text(1112+117*x,590,f"{x:g}",19,muted,400,'middle')
    p.text(48,616,'横线为配对重采样的近似 95% 区间。末行点估计 −0.05，区间从 −0.80 到 +0.75。',22,muted)
    p.footer('平均准确率接近基线。单看数字 8，逐行校准后仍由 98.5% 降到 96.5%。','ptq.json')


def parity():
    data=read('parity')['cases']
    p=Plate(6,'NUMERICS    /    PARITY','输出词没变，概率已经偏了','固定三条请求，各重放 5 个位置。彩格表示该位置至少有一个请求偏离，数字是偏离的请求数。')
    for j in range(5):
        p.text(366+124*j,264,'t = '+str(j),22,muted,700,'middle')
    p.text(52,264,'注入条件',23,ink,700)
    p.text(1013,264,'异常位置',22,ink,700,'middle')
    p.text(1162,264,'首选词改变',22,ink,700,'middle')
    for i,((k,v),label) in enumerate(zip(data.items(),['健康基线','位置编号错误','因果遮罩泄漏','交换两条缓存','交换后重建'])):
        y=289+i*61
        p.text(51,y+33,label,23,ink,600)
        for j in range(5):
            n=sum(r['t']==j and r['first_stage'] is not None for r in v['rows'])
            p.box(310+124*j,y,112,48,[pale,mint,'#ffcd9a',orange][n],7)
            p.text(366+124*j,y+33,n or '·',23,white if n==3 else ink,700,'middle')
        for j,m in enumerate(['mismatches','top1_flips']):
            count=v['summary'][m]
            p.text(1013+149*j,y+33,str(count)+' / 15',23,orange if count else teal,700,'middle')
    p.text(50,620,'在 t = 2 交换缓存后，错误会传到后续位置。下次读取前重建缓存，只留下当步的两处偏差。',22,muted)
    p.footer('遮罩泄漏时，3 条请求的首选词仍然正确。逐层比较才能找出第一个错误位置。','parity.json')


def timeline():
    p=Plate(7,'ML SYSTEMS    /    POINT IN TIME','做决定的那一秒，系统能读到什么？','同一台设备，两条测量记录。横轴为相对决策时刻的秒数，彩条表示事件发生到实际可读之间的延迟。')
    X=lambda t:262+13*(t+60)
    p.box(X(0),279,13*12,261,amber,0)
    for i in [-60,-50,-40,-30,-20,-10,0,10]:
        p.text(X(i),260,str(i),22,muted,600,'middle')
        p.line(X(i),279,X(i),540,light,2)
    p.line(X(0),276,X(0),542,orange,3,'7 6')
    for j,(a,b,v,tag,color) in enumerate([(-60,-30,'0.2','较早测量',teal),(-2,6,'1.7','最近测量',orange)]):
        y=346+j*130
        p.text(53,y+6,tag,24,ink,700)
        p.text(53,y+39,'测量值  '+v,22,muted)
        p.line(X(a),y,X(b),y,color,11)
        p.dot(X(a),y,14,color)
        p.dot(X(a),y,7,white)
        p.dot(X(b),y,14,color)
        p.text(X(a),y-29,f'{a} s  发生',22,color,600,'middle' if not j else 'end')
        p.text(X(b),y+48,f'{b:+} s  可读',22,color,600,'middle')
    p.text(972,353,'线上决策',23,orange,700,'end')
    p.line(985,346,1032,346,orange,2)
    p.text(53,602,'回填后的离线表会选中 1.7。当时只能拿到 0.2，两条路径必须使用相同的可见性规则。',23,muted)
    p.footer('将最新记录的写入延迟从 8 秒改为 2 秒，恰好赶上决策。再延迟 1 秒，偏差就会重现。','w07.py')


def gateway():
    d=read('gateway')
    p=Plate(8,'SERVING    /    ADMISSION CONTROL','更高的达标吞吐，是用什么换来的？','真实本机 HTTP 请求 · 生成延迟由计时器模拟 · 2 个工作槽 · 每组 4 轮，每轮 42 个计划到达')
    for j,(text,col) in enumerate([('按时完成',teal),('完成但超时',orange),('拒绝',muted)]):
        p.box(50+j*208,244,24,24,col,4)
        p.text(86+j*208,264,text,22,ink,600)
    p.text(1212,265,'每个方格 = 一条请求',21,muted,400,'end')
    for i,(method,label) in enumerate([('unlimited','无界等待'),('bounded','最多等待 2 条')]):
        trials=sorted([t for t in d['trials'] if t['policy']==method],key=lambda t:t['trial'])
        y=304+i*164
        p.text(51,y+35,label,24,ink,700)
        g=d['summary'][method]['median_goodput']
        p.text(51,y+82,f'{g:.2f} 请求/s',23,teal,700)
        for j,t in enumerate(trials):
            for r in t['rows']:
                col=teal if r['passed'] else (muted if r['status']!=200 else orange)
                p.box(256+19*r['rid'],y+j*27,15,23,col,3)
        n=sum(t['stats']['all']['passed'] for t in trials)
        rejected=sum(t['stats']['all']['rejected'] for t in trials)
        p.text(1080,y+38,f'{n} 次达标',22,teal,700)
        p.text(1080,y+82,f'{rejected} 次拒绝',22,muted,700)
    p.text(52,614,'每行是一轮，按请求编号排列。左列是四轮达标请求速率的中位数，右列按四轮合计。',22,muted)
    p.footer('把拒绝计入分母。服务目标若不允许高拒绝率，仍需扩容、限流或降低单次服务成本。','gateway.json')



def routing():
    p=Plate(9,'TRAFFIC    /    ROUTING','缓存命中最多的策略，首字也最快吗？','Mooncake 工具轨迹 · 23,608 个请求 · 三副本排队模拟 · 两种到达速度 · 首字时限 800 ms')
    data=read('routing')['traces']['toolagent_trace.jsonl']['results']
    p.text(49,270,'策略',23,ink,700)
    p.text(374,270,'输入复用率',23,ink,700,'middle')
    p.text(894,270,'首字达标率   /   原时钟与两倍速',23,ink,700,'middle')
    for i,label in enumerate(['轮询','最短队列','前缀优先','估算成本']):
        y=321+i*78
        a,b=data[i],data[i+4]
        p.text(51,y+12,label,23,ink,700)
        for j,r in enumerate([a,b]):
            val=r['pass_pct']
            color=teal if not j else blue
            p.text(374,y+26*j,f"{r['token_reuse_pct']:.2f}%",21,color,600,'middle')
            p.box(540,y-14+26*j,600,17,pale,3)
            p.box(540,y-14+26*j,val*6,17,color,3)
            p.text(1218,y+26*j,f"{val:.2f}%",21,color,600,'end')
    p.text(50,618,'每组上行是原始到达时钟，下行把间隔减半。输入复用率变化很小，达标率却大幅下降。',22,muted)
    p.footer('成本路由把排队也计入决策。先验证服务时间假设，再讨论真实集群的收益。','routing.json')


def canary():
    p=Plate(10,'DEPLOYMENT    /    CANARY','标签都到齐了，结论为什么还会反转？','合成设备数据 · 候选减基线的 Brier 差值 · 越低越好 · 圆点是估计值，横线是重采样区间')
    d=read('canary')
    rows=[('24 h  已成熟设备',d['early']['overall'],'device_ci'),
          ('96 h  逐行抽样',d['mature']['overall'],'row_ci'),
          ('96 h  按设备抽样',d['mature']['overall'],'device_ci'),
          ('96 h  仅老设备',d['mature']['groups']['legacy'],'device_ci'),
          ('修复后  老设备',d['patched']['groups']['legacy'],'device_ci')]
    X=lambda val:542+val*4050
    for v in [-.05,0,.05,.1,.15]:
        p.text(X(v),259,f'{v:.2f}',21,muted,500,'middle')
        p.line(X(v),275,X(v),573,light if v else ink,2)
    p.line(X(.01),275,X(.01),573,orange,2,'4 6')
    for i,(label,r,k) in enumerate(rows):
        color=[blue,blue,blue,orange,teal][i]
        y=306+i*60
        p.text(49,y+6,label,23,ink,600)
        lo,hi=r[k]
        p.line(X(lo),y,X(hi),y,color,5)
        for v in [lo,hi]:p.line(X(v),y-8,X(v),y+8,color,3)
        p.dot(X(r['delta']),y,10,color)
        p.text(X(hi)+22,y+7 if i!=3 else y-22,f"{r['delta']:+.4f}",21,color,700,'start' if i!=3 else 'end')
    p.text(52,612,'竖虚线是课堂损害阈值 +0.01。老设备的整个区间都超过它，即使总体均值看起来略有改善。',22,muted)
    p.footer('设备内记录彼此相关。改用设备重采样，保留版本分组，避免把多次上报误当成独立证据。','canary.json')


if __name__ == '__main__':
    for draw in (attention, restart, cluster, pages, ptq, parity, timeline, gateway, routing, canary):
        draw()
