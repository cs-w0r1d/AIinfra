from pathlib import Path
from playwright.sync_api import sync_playwright
import shutil, os
os.chdir(Path(__file__).resolve().parents[2])
with sync_playwright() as t:
 b=t.chromium.launch(executable_path=shutil.which('chromium'))
 page=b.new_page()
 page.set_content(Path('course.html').read_text())
 page.evaluate(r"""()=>{
    let chapters=[...document.querySelectorAll('article')];
    chapters.filter(node=>node.querySelector('h1').textContent.match(/^(labs|tests|tools|results|challenge)\//)).forEach(node=>node.remove());
    chapters.forEach(node=>node.hidden=false);
    document.querySelectorAll('details').forEach(el=>el.open=true);
    document.querySelectorAll('aside,#top,.tool,.bar,#hero,footer,header').forEach(el=>el.remove());
    document.querySelectorAll('a[href^="#"]').forEach(el=>{if(!document.getElementById(el.hash.slice(1)))el.replaceWith(document.createTextNode(el.textContent))});
    document.querySelectorAll('img').forEach(el=>el.removeAttribute('alt'));
    const hero=document.querySelector('#README figure');
    document.querySelector('#README').insertAdjacentHTML('afterbegin','<section class="front"><div>AI INFRA　 /　 2026.12　　 03</div><h1>AI 基础设施<br>求职实战课</h1><p>56 天学习手册　·　第三版</p><section id="art"></section><h3>从算子到集群，从训练到上线</h3><p>八周主课　 /　 十二节论文课　 /　 八项工程实验<br>专项选修　 /　 编程挑战　 /　 闭卷自测与答辩</p></section>');
    document.getElementById('art').append(hero.querySelector('img'));hero.remove()
    document.querySelector('#README h1:not(.front h1)+p+p').innerText='从 56 天日历开始，每天完成一项任务。代码与配套记录见课程包，所有命令从解压后的根目录执行。';
    for (let a of document.querySelectorAll('figure.plate figcaption')) a.textContent=a.textContent.replace('　·　点击放大','');
 }""")
 page.add_style_tag(content="""
 @page { size:A4; margin:18mm 16mm 19mm }
 body{font:10.5pt/1.68 "Noto Sans CJK SC",sans-serif;color:#183341;-webkit-print-color-adjust:exact}
 .front {background:#0e3b40;color:#d5ede2;padding:14mm 14mm;height:253mm;break-after:page;border-radius:3mm}
 .front h1{font-size:42pt!important;line-height:1.36;color:white;margin-top:7mm!important}
 .front div{font-size:13pt;color:#cdf895;letter-spacing:.12em}.front h3{color:#d3f4ab;font-size:16pt}
 .front p{font-size:12pt!important;color:#d3ede8!important}
 .front img{width:100%;margin:4mm auto 1mm;border-radius:5px}.front hr{border:0;border-top:1px solid #80a6a7;margin:26mm 0 13mm}
 article{break-before:page}article:first-of-type{break-before:auto}
 h1,#README h1{font-size:21pt}h2{font-size:15pt;margin:1.2em 0 .7em;padding-top:.65em}h3{font-size:12pt}
 h1,h2,h3,summary{break-after:avoid}
 figure.plate img{max-height:100mm;object-fit:contain} .tbl{max-width:100%} pre,pre code{white-space:pre-wrap;word-break:break-word;overflow-wrap:anywhere;font:8.8pt/1.48 monospace}
 .snippet,.tbl,pre{overflow:visible;break-inside:auto}pre{padding:10px 14px}
 p,li{orphans:2;widows:2}td,th{white-space:normal;padding:6px 8px;word-break:normal;overflow-wrap:anywhere;font-size:9pt}
 .tbl{margin:10px 0}summary{list-style:none}details{break-inside:avoid}
 figure{padding:2mm;margin:4mm 0}figure img{max-height:148mm}
 article[id="07"],#trace,#cuda,#bench{font-size:10.2pt;line-height:1.57} #cards details,#viva details{margin:8px 0;padding:13px} #plan label{padding:6px 8px 6px 38px}#plan input{top:8px;width:15px;height:15px}
 #plan li{margin:6px 0}#plan h2{margin-top:13px}
 """)
 page.evaluate('document.fonts.ready')
 page.evaluate('Promise.all([...document.images].filter(x=>x.src).map(x=>x.decode()))')
 page.pdf(path='AIinfra-56days.pdf',format='A4',print_background=True,display_header_footer=True,header_template='<div></div>',footer_template='<div style="font-size:9px;color:#386661;width:100%;padding:0 16mm;display:flex;justify-content:space-between;"><span>AI INFRA　/　56 DAYS</span><span><span class="pageNumber"></span>　/　<span class="totalPages"></span></span></div>',prefer_css_page_size=True,outline=True)
 b.close()
