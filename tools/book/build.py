from pathlib import Path
from urllib.parse import unquote
import ast, html, re, base64, json, os, shutil
from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from playwright.sync_api import sync_playwright
from pygments import highlight
from pygments.lexers import get_lexer_by_name
from pygments.formatters import HtmlFormatter

tmp=Path(__file__).resolve().parent
os.chdir(tmp.parents[1])
extras = {p.as_posix().replace('/', '_').replace('.', '_'):p
          for pattern in ['labs/*.py', 'labs/*.cu', 'starters/*.py','gpu_labs/*.py', 'challenge/*.py','tools/reproduce.py','tools/papers.py','tools/ratings.py','tests/*.py','results/*.json']
          for p in sorted(Path('.').glob(pattern))}
ids={p:key for key,p in extras.items()}
widgets=BeautifulSoup((tmp/'widgets.html').read_text(encoding="utf-8"),'html.parser')
records={name:json.loads(Path(f'results/{name}.json').read_text(encoding="utf-8")) for name in ['gateway','parity']}
records['quizzes']=json.loads((tmp/'pictures.json').read_text(encoding="utf-8"))
picture_slugs = {
    '核心直觉-' + title.lower().replace(' ', '-'): 'pic-' + title[:2]
    for title in re.findall(r'^## \[核心直觉\] (.+)$', Path('docs/pictures.md').read_text(encoding="utf-8"), re.M)
}
# Data-only extraction keeps the build independent of modules installed in the lab environment.
counter_node = next(n for n in ast.parse(Path('labs/paper08.py').read_text(encoding="utf-8")).body
                    if isinstance(n, ast.Assign) and n.targets[0].id == 'SNAPSHOT')
records['prefix'] = {k: row[2] for k, row in ast.literal_eval(counter_node.value).items()}

def asset(path):
    mime={'.svg':'image/svg+xml','.png':'image/png'}[path.suffix]
    return f"data:{mime};base64,"+base64.b64encode(path.read_bytes()).decode()

md=MarkdownIt('commonmark',{'html':False}).enable('table').enable('strikethrough')
groups=[
('学习路线',[('README','课程导览'),('pictures','图解入门 · 12 张图'),('plan','56 天日历'),('joint','双库联学 · 12 周'),('glossary','术语、符号与单位'),('practice','11 道填空练习'),('studio','从零实作 · CS336 对照'),('00','预备课 · Transformer')]),
('八周主课',list(zip([f'{i:02}' for i in range(1,9)],['GPU 与注意力','分布式训练','GPU 虚拟化与调度','推理引擎','压缩与低精度','训推一致性','ML 系统与发布','结课 · 容量决策']))),
('六项系统推演',[('sm','GPU · SM 调度与 L2'),('context','训练 · 上下文并行'),('kv','KV Cache · MLA'),('decode','解码 · 稀疏索引复用'),('microscale','低精度 · MXFP4'),('rollout','RL · 异步采样偏差')]),
('系统专题与真机实验',[('gpu','五组实验与验收'),('hardware','GPU 微架构与算子'),('network','互连与集合通信'),('storage','数据供给与快照'),('reliability','集群运维与排障'),('serving','推理服务与结构化输出'),('portable','推理部署与跨平台适配'),('rlinfra','强化学习系统'),('finetune','低秩微调与量化评测')]),
('论文与实验',[('research','论文路线与评审分数')]+[(f'paper{i:02}',f'{i:02} '+s) for i,s in enumerate(['FA4 的周期预算', '专家并行与热点', '异构 GPU 公平排班', '投机解码与拒绝修正', '低精度与异常通道', 'DAPO 的采样成本', '训练错例与分组风险', '远端 KV 的盈亏平衡点', '长上下文与按头压缩', 'Engram 条件记忆', 'DuQuant 真机记录审计', 'QLoRA 与低秩适配'],1)]+[('viva','24 道闭卷迁移题')]),
('进阶工程实验',[('reproduce','实验复跑指南'),('attention','01 分块与算子计时'),('restart','02 断点恢复验证'),('cluster','03 多卡作业与预约'),('routing','04 多副本前缀路由'),('ptq','05 量化与逐样本审计'),('parity','06 Transformer 对账'),('canary','07 延迟标签与回滚'),('gateway','08 HTTP 准入控制'),('challenge','编程挑战与自动评分'),('defense','作品答辩任务书')]),
('专项实验',[('cuda','CUDA 矩阵转置'),('compiler','AI 编译与断图'),('ddp','双进程 DDP'),('trace','Mooncake 轨迹'),('bench','流式服务测量')]),
('复习与求职',[('frontier','前沿研读与论文'),('cards','24 张自测卡'),('interview','模拟面试')]),
('源码与参考结果',[(key,p.as_posix()) for key,p in extras.items()])]
toc={key:title for _,g in groups for key,title in g}
assert len(toc)==sum(len(g) for _,g in groups)
assert {p.stem for p in Path('docs').glob('*.md')} == set(toc)-set(extras)-{'README'}
nav=''
for name,group in groups:
    nav+=f'<h4>{name}</h4>'
    for k,title in group:
        number=f'<em>{k}</em> ' if k.isdecimal() else ''
        nav+=f'<a href="#{k}">{number}{title}</a>'
panes=[]
figs=0
def wrap_pre(soup,txt,lang=''):
    tag=soup.new_tag('div',attrs={'class':'snippet'})
    head=soup.new_tag('div',attrs={'class':'bar'})
    head.string=lang or 'TEXT'
    btn=soup.new_tag('button',attrs={'class':'copy'})
    btn.string='复制'
    head.append(btn)
    tag.append(head)
    try: content=highlight(txt,get_lexer_by_name(lang),HtmlFormatter(nowrap=True))
    except Exception: content=html.escape(txt)
    tag.append(BeautifulSoup('<pre><code>'+content+'</code></pre>','html.parser'))
    return tag

levels = ('核心直觉', '数学推导 / 源码机制', '工程反例 / 排障深水区')
badge = re.compile(r'^(#{2,4}) \[(' + '|'.join(map(re.escape, levels)) + r')\] ', re.M)
display_math = re.compile(r'^\$\$[ \t]*\n(.*?)^\$\$[ \t]*$', re.M | re.S)


def annotate(soup, labels, chapter):
    """Mark sibling blocks after expanding widgets. Keep the heading text usable for anchors."""
    headings = soup.select('h2, h3, h4')
    for h, label in zip(headings, labels, strict=True):
        h['data-tier'] = label
        h['data-band'] = str(levels.index(label) + 1)
    band = None
    for item in soup.find_all(recursive=False):
        if item.has_attr('data-tier'):
            band = item['data-band']
        elif band:
            item['data-band'] = band
    if len(set(labels)) > 1 and chapter != 'viva':
        controls = BeautifulSoup(
            '<div class="reading" role="group" aria-label="阅读层次">'
            '<button data-mode="1">只看直觉</button><button data-mode="2">加上推导</button>'
            '<button data-mode="3">阅读全文</button></div>', 'html.parser')
        soup.select_one('.intuition').insert_after(controls)


def math_css(directory):
    """Bundle the KaTeX fonts so that local HTML and PDF need no CDN."""
    def font(match):
        data = base64.b64encode((directory / match[1]).read_bytes()).decode()
        return f'url(data:font/woff2;base64,{data}) format("woff2")'
    css = (directory / 'katex.min.css').read_text(encoding="utf-8")
    css = re.sub(r'url\((fonts/[^)]+\.woff2)\)[^}]*', font, css)
    assert 'url(fonts/' not in css
    return '/*\n' + (directory.parent / 'LICENSE').read_text(encoding="utf-8") + '\n*/\n' + css


with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium'))
    p=b.new_page()
    mermaid_path = Path(os.environ.get('MERMAID_JS',tmp/'node_modules/mermaid/dist/mermaid.min.js'))
    katex = Path(os.environ.get('KATEX_DIST',mermaid_path.parents[2]/'katex/dist'))
    p.add_script_tag(path=mermaid_path)
    p.add_script_tag(path=katex/'katex.min.js')
    p.evaluate("""mermaid.initialize({startOnLoad:false,theme:'base',flowchart:{htmlLabels:false,curve:'basis',nodeSpacing:30,rankSpacing:32,padding:12},themeVariables:{fontFamily:'sans-serif',fontSize:'16px',primaryColor:'#def4ef',primaryTextColor:'#143845',primaryBorderColor:'#258978',lineColor:'#417b7a',tertiaryColor:'#fff3d7',edgeLabelBackground:'#fdfbf5'}})""")
    for i,(k,title) in enumerate(toc.items()):
        if k in extras:
            path=extras[k]
            soup=BeautifulSoup(f'<h1>{path}</h1>','html.parser')
            soup.append(wrap_pre(soup,path.read_text(encoding="utf-8"),{'.cu':'cuda','.py':'python','.json':'text'}[path.suffix]))
        else:
            path=Path('README.md' if k=='README' else f'docs/{k}.md')
            txt=path.read_text(encoding="utf-8")
            if k=='README':
                txt=txt[:txt.index('**[下载完整课程')]+'从 [56 天日历](docs/plan.md) 开始。进度保存在当前浏览器，运行代码需解压完整课程包。\n\n'+txt[txt.index('## 怎么用这套课'):]
            labels = [tag for _,tag in badge.findall(txt)]
            txt = badge.sub(r'\1 ', txt)
            txt = display_math.sub(r'```math\n\1```', txt)
            assert '$$' not in txt, path
            soup=BeautifulSoup(md.render(txt),'html.parser')
            if k != 'README':
                assert soup.blockquote.get_text().strip().startswith('30 秒直觉卡'), path
                soup.blockquote['class'] = 'intuition'
                assert levels[0] in labels, path
            if k=='README':
                for img in soup.select('img')[1:]:
                    img.parent.decompose()
            if k=='pictures':
                headings = soup.select('h2')
                assert len(headings) == len(records['quizzes']) == len(picture_slugs) == 12
                for n, (h, quiz) in enumerate(zip(headings, records['quizzes']), 1):
                    assert h.get_text().startswith(f'{n:02} ')
                    card = soup.new_tag('section', attrs={'class':'pic', 'id':f'pic-{n:02}'})
                    h.insert_before(card)
                    card.append(h.extract())
                    while (node := card.find_next_sibling()) and node.name != 'h2':
                        card.append(node.extract())
                    assert Path(card.img['src']).stem == 'learn-' + quiz['id']
            for img in soup.select('img'):
                src=path.parent/img['src']
                img['src']=asset(src)
                fig=soup.new_tag('figure',attrs={'class':'plate'})
                img.parent.replace_with(fig)
                fig.append(img)
                cap=soup.new_tag('figcaption')
                cap.string=img['alt']+'　·　点击放大'
                fig.append(cap)
            if k=='paper04':
                soup.select('h2')[1].insert_before(widgets.find(id='sampler'))
            if k in ('parity','gateway','paper08','viva','context'):
                soup.select_one('.intuition').insert_after(widgets.find(id={'context':'cpDemo','parity':'debugger','gateway':'whatif','paper08':'transport','viva':'marking'}[k]))
            for a in soup.select('a[href]'):
                dest=a['href']
                if dest.startswith('http'):
                    a['target']='_blank'
                    a['rel']='noopener noreferrer'
                else:
                    name=dest.split('#')[0]
                    assert (path.parent/name).is_file(),name
                    src=(path.parent/name).resolve().relative_to(Path.cwd())
                    slug=ids.get(src,src.stem)
                    assert slug in toc
                    fragment = dest.partition('#')[2]
                    if slug == 'pictures' and fragment:
                        fragment = picture_slugs[unquote(fragment)]
                    a['href']='#'+slug+(':'+fragment if fragment else '')
            for pre in soup.select('pre'):
                lang=pre.code.get('class',[''])[0].removeprefix('language-')
                code=pre.get_text()
                if lang=='math':
                    eq = p.evaluate("""s=>katex.renderToString(s,{displayMode:true,throwOnError:true,
                                    trust:false,output:'htmlAndMathml'})""",code.strip())
                    pre.replace_with(BeautifulSoup('<div class="formula">'+eq+'</div>','html.parser'))
                    continue
                if lang!='mermaid':
                    pre.replace_with(wrap_pre(soup,code,lang))
                    continue
                figs+=1
                svg=p.evaluate("""async ([id,txt])=>{let {svg}=await mermaid.render(id,txt.replace('flowchart LR','flowchart TD'));return svg}""",['fig'+str(figs),code])
                raw=BeautifulSoup(svg,'html.parser')
                vb=list(map(float,raw.svg['viewbox'].split()))
                if 'xmlns=' not in svg: svg=svg.replace('<svg ','<svg xmlns="http://www.w3.org/2000/svg" ',1)
                data=base64.b64encode(svg.encode()).decode()
                fig=soup.new_tag('figure')
                img=soup.new_tag('img',src='data:image/svg+xml;base64,'+data,width=str(round(vb[2])),alt='流程图 '+str(figs)+'。'+code.strip())
                fig.append(img)
                cap=soup.new_tag('figcaption')
                cap.string=f'图 {figs:02}   ·   点击放大'
                fig.append(cap)
                pre.replace_with(fig)
            for table in soup.select('table'):
                table.wrap(soup.new_tag('div',attrs={'class':'tbl'}))
            if k=='plan':
                for j,li in enumerate(soup.select('li'),1):
                    frag=li.contents[0]
                    frag.replace_with(str(frag).replace('[ ] ',''))
                    label=soup.new_tag('label')
                    for c in list(li.contents):label.append(c.extract())
                    label.insert(0,soup.new_tag('input',attrs={'type':'checkbox','data-day':j}))
                    li.append(label)
                assert j==56
            if k in ('00','03','08'):
                heading, wid = {'00': ('5.5 ', 'echo'), '03': ('4.4 ', 'placement'),
                                '08': ('5.5 ', 'lifetime')}[k]
                next(h for h in soup.select('h3') if h.get_text().startswith(heading)).insert_before(widgets.find(id=wid))
            if k=='04':
                soup.select_one('.intuition').insert_after(BeautifulSoup((tmp/'calc').read_text(encoding="utf-8"),'html.parser'))
            if k=='README':soup.h1.string='AI Infra 求职实战课'
            if k=='trace':soup.select_one('.intuition').insert_after(BeautifulSoup((tmp/'trace').read_text(encoding="utf-8"),'html.parser'))
            if k != 'README':
                annotate(soup, labels, k)
            if k in ('cards','viva','studio'):
                for h in soup.select('h3'):
                    answer=h.find_next_sibling('p')
                    detail=soup.new_tag('details')
                    h.name='summary'
                    h.wrap(detail)
                    detail['data-band'] = h['data-band']
                    detail.append(answer.extract())
        seq=list(toc)
        intro=f'{i+1:02}   /   {len(toc)}' if i else '2026.12    /    第 7 版'
        prev=f'<a href="#{seq[i-1]}">← {toc[seq[i-1]]}</a>' if i else '<span></span>'
        nxt=f'<a href="#{seq[i+1]}">{toc[seq[i+1]]} →</a>' if i<len(toc)-1 else '<a href="#README">回到导览 ↑</a>'
        extra=f'<a class="lablink" href="#labs_w{k}_py">查看配套实验 w{k}.py ↗</a>' if k.isdigit() and int(k) else ''
        panes.append(f'<article id="{k}" hidden><header>{intro}{extra}</header>{soup}<footer>{prev}{nxt}</footer></article>')
    b.close()
script=(tmp/'script').read_text(encoding="utf-8")+'\nconst records='+json.dumps(records,ensure_ascii=False).replace('</','<\\/')+';\n'+(tmp/'widgets.js').read_text(encoding="utf-8")
result=(tmp/'template').read_text(encoding="utf-8").replace("</style>",math_css(katex)+(tmp/"layout.css").read_text(encoding="utf-8")+"</style>").replace("@@SCRIPT@@",script).replace("@@NAV@@",nav).replace('@@PANES@@',''.join(panes))
Path('course.html').write_text(result, encoding="utf-8")
print(len(toc),'pages',figs,'charts',len(result))
