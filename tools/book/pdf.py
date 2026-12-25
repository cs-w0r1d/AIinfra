"""Export the illustrated seventh edition and a separate 12-page picture booklet."""
import os
from pathlib import Path
import shutil
from io import BytesIO

from playwright.sync_api import sync_playwright
from pypdf import PdfWriter
from pypdf.generic import NameObject, TextStringObject


def write_book(data, filename):
    """Repair Chromium's occasionally doubled heading text at A4 page breaks."""
    book = PdfWriter(BytesIO(data), incremental=True)
    if filename == 'AIinfra-pictures.pdf' and len(book.pages) != 12:
        raise ValueError('Expected exactly one page per illustrated lesson')
    def normalize(node):
        while node is not None:
            title = node['/Title']
            half = len(title) // 2
            if half and title[:half] == title[half:]:
                node[NameObject('/Title')] = TextStringObject(title[:half])
            if '/First' in node:
                normalize(node['/First'])
            node = node['/Next'] if '/Next' in node else None
    normalize(book.root_object['/Outlines']['/First'])
    if book.list_objects_in_increment():
        book.write(filename)
    else:
        Path(filename).write_bytes(data)
    print(filename, len(book.pages), 'pages')


def export(page, filename, title, footer):
    page.evaluate("(title) => document.title = title", title)
    page.evaluate(r"""() => {
        for (const a of document.querySelectorAll('a[href^="#"]')) {
            const id = a.hash.slice(1);
            if (id.startsWith('pictures:pic-')) a.setAttribute('href', '#' + id.split(':')[1]);
            if (!document.getElementById(a.hash.slice(1))) a.replaceWith(...a.childNodes);
        }
    }""")
    page.evaluate("document.fonts.ready")
    page.evaluate("Promise.all([...document.images].filter(x => x.src).map(x => x.decode()))")
    data = page.pdf(
        format="A4", print_background=True, prefer_css_page_size=True,
        display_header_footer=True, outline=True, tagged=True, header_template="<div></div>",
        footer_template=f"""
        <div style="font:9px sans-serif;letter-spacing:1px;color:#386661;width:100%;
                    padding:0 16mm;display:flex;justify-content:space-between">
          <span>AI INFRA　/　{footer}　·　07</span>
          <span><span class="pageNumber"></span>　/　<span class="totalPages"></span></span>
        </div>""",
    )
    write_book(data, filename)


os.chdir(Path(__file__).resolve().parents[2])
with sync_playwright() as t:
 b=t.chromium.launch(executable_path=shutil.which('chromium'))
 page=b.new_page()
 page.emulate_media(media='print')
 page.set_content(Path('course.html').read_text(encoding="utf-8"))
 page.evaluate(r"""()=>{
    const pictures = document.querySelectorAll('#pictures > section.pic');
    if (pictures.length !== 12) throw new Error('Rebuild course.html with all 12 picture lessons first.');
    pictures.forEach((node, i) => {
        if (!node.querySelector('figure.plate img') || node.querySelectorAll('.print-quiz p').length !== 3)
            throw new Error('Missing figure or print quiz in ' + node.id);
        node.dataset.folio = '图解　' + String(i + 1).padStart(2, '0') + '　/　12';
    });
    // Keep the first card's section separate from the preceding chapter in the PDF outline.
    const heading = document.querySelector('#pictures > h1');
    pictures[0].prepend(heading);
    // A standalone card can still lead to its chapter or its runnable example on GitHub.
    const github = 'https://github.com/cs-w0r1d/AIinfra/blob/main/';
    for (const link of document.querySelectorAll('#pictures .pic p a[href^="#"]')) {
        const id = link.hash.slice(1);
        if (/^0[0-8]$/.test(id)) link.dataset.chapter = github + 'docs/' + id + '.md';
        if (id === 'tests_test_pictures_py') link.href = github + 'tests/test_pictures.py';
    }
    let chapters=[...document.querySelectorAll('article')];
    chapters.filter(node=>node.querySelector('h1').textContent.match(/^(labs|tests|tools|results|challenge|starters|gpu_labs)\//)).forEach(node=>node.remove());
    chapters.forEach(node=>node.hidden=false);
    document.querySelectorAll('details').forEach(el=>el.open=true);
    document.querySelectorAll('aside,#top,.tool,.bar,#hero,footer,header,.chapter-toc,.toc-back,.reading').forEach(el=>el.remove());
    document.querySelectorAll('img[src]').forEach(el=>el.loading='eager');
    const hero=document.querySelector('#README figure');
    document.querySelector('#README').insertAdjacentHTML('afterbegin','<section class="front"><div>AI INFRA　 /　 2026.12　　 07</div><h1>AI 基础设施<br>求职实战课</h1><p>56 天学习手册　·　第七版</p><section id="art"></section><h3>从算子到集群，从训练到上线</h3><p>9 项从零实作　 /　 8 周主课　 /　 12 节论文课<br>11 道填空　 /　 6 项系统推演　 /　 5 组真机实验</p></section>');
    document.getElementById('art').append(hero.querySelector('img'));hero.remove()
    document.querySelector('#README h1:not(.front h1)+p+p').innerText='先看从零实作路线，再按 56 天日历安排实验。代码与配套记录见课程包，所有命令从解压后的根目录执行。';
    for (const a of document.querySelectorAll('figure.plate figcaption'))
        a.textContent = a.textContent.replace(/\s*[·・]?\s*点击放大\s*$/, '');
 }""")
 page.set_viewport_size({'width':673,'height':1000})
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
 #README:not(.front){font-size:10pt;line-height:1.58} #README td,#README th{padding:5px 7px}
 article[id="07"],#trace,#cuda,#bench{font-size:10.2pt;line-height:1.57} #cards details,#viva details{margin:8px 0;padding:13px} #plan label{padding:6px 8px 6px 38px}#plan input{top:8px;width:15px;height:15px}
 #plan li{margin:3px 0}#plan h2{margin-top:11px}#plan label{line-height:1.51;padding-block:4px}
 #paper04,#paper06,#attention,#studio,#sm,#microscale{font-size:10.3pt;line-height:1.59}
 #paper04 p,#paper06 p,#attention p,#trace p{margin:.86em 0}
 :is(#studio,#sm,#microscale) p{margin:.76em 0}
 :is(#studio,#sm,#microscale) h2{margin-top:.95em;padding-top:.5em}
 :is(#sm,#microscale,#context,#kv,#decode,#rollout) .snippet{break-inside:avoid}
 article:is([id="02"],[id="04"]){line-height:1.63}
 article:is([id="02"],[id="04"]) p{margin:.91em 0}
 #practice,#cluster,#ddp,article[id="01"]{line-height:1.59}
 :is(#practice,#cluster,#ddp,article[id="01"]) p{margin:.85em 0}
 #cards details{margin:6px 0;padding:10px 12px}
 #trace h2,#trace h3{margin-top:1.2em;padding-top:.4em}
 #trace pre,#trace pre code{line-height:1.38}
 #trace .snippet{margin:10px 0}#trace table td{padding:4px 7px}

 /* An A4 page leaves 178 × 260 mm inside the margins. Only break between cards. */
 #pictures {display:block; width:178mm; max-width:100%; padding:0; margin:0 auto}
 #pictures > :not(section.pic), #pictures .pic-tools, #pictures .quiz {display:none!important}
 #pictures > section.pic {
   display:flow-root; margin:0; padding:0; border:0; border-radius:0;
   background:white; box-shadow:none; break-inside:avoid;
   font:12pt/1.62 "Noto Sans CJK SC",sans-serif;
 }
 #pictures > section.pic ~ section.pic {break-before:page}
 #pictures > section.pic::before {
   content:attr(data-folio); display:block; color:#007469; font-size:9pt;
   font-weight:700; letter-spacing:.1em; border-top:1mm solid #08786c; padding-top:2mm;
 }
 #pictures .pic:first-of-type::before{display:none}
 #pictures .pic h1 {color:#007469; font-size:9pt; line-height:1.58; margin:0;
   letter-spacing:.1em; border-top:1mm solid #08786c; padding-top:2mm}
 #pictures .pic h2 {font-size:17pt; line-height:1.35; margin:1mm 0 3mm; padding:0; border:0}
 #pictures .pic figure.plate {
   margin:0 auto 3.5mm; padding:0; border:0; background:white; overflow:visible;
 }
 #pictures .pic figure.plate img {
   display:block; width:100%; height:var(--picture-height, 137mm);
   max-height:none; object-fit:contain; margin:0 auto;
 }
 #pictures .pic figure.plate figcaption {
   display:block; font-size:9pt; line-height:1.45; margin:1.5mm 0 0; color:#476265;
 }
 #pictures .pic > p {margin:2mm 0; font:inherit}
 #pictures .pic .print-quiz {
   display:block!important; margin:4mm 0 0; padding:3mm 4mm;
   border-left:1.1mm solid #08786c; background:#eff7f4;
   font-size:11pt; line-height:1.6; break-inside:avoid;
 }
 #pictures .print-quiz p {font:inherit; margin:0; color:#25464d}
 #pictures .print-quiz p:first-child {font-weight:700}
 #pictures .print-quiz p:nth-child(2) {margin:1.5mm 0 2mm; color:#116452}
 #pictures .print-quiz p:last-child {border-top:1px solid #bfdcd3; padding-top:2mm}
 """)
 # Allow for font substitution or extra lines in a caption without clipping text.
 page.evaluate("""async () => {
    await document.fonts.ready;
    for (const block of document.querySelectorAll('.formula')) {
        const math = block.querySelector('.katex-html');
        const width = math.getBoundingClientRect().width;
        if (width > block.clientWidth)
            block.style.fontSize = (block.clientWidth - 4) / width + 'em';
    }
    const pxPerMM = 96 / 25.4;
    for (const card of document.querySelectorAll('#pictures > section.pic')) {
        const overflow = card.getBoundingClientRect().height / pxPerMM - 254;
        if (overflow > 0) card.style.setProperty('--picture-height', (137 - Math.ceil(overflow)) + 'mm');
        if (card.getBoundingClientRect().height / pxPerMM > 258)
            throw new Error('Picture lesson cannot fit on A4: ' + card.id);
    }
 }""")
 export(page, 'AIinfra-56days.pdf', 'AI 基础设施求职实战课 · 56 天学习手册 · 第七版', '56 DAYS')
 page.evaluate("""() => {
    document.body.replaceChildren(document.getElementById('pictures'));
    for (const a of document.querySelectorAll('a[data-chapter]')) a.href = a.dataset.chapter;
 }""")
 export(page, 'AIinfra-pictures.pdf', 'AI 基础设施求职实战课 · 12 张入门图解 · 第七版', 'PICTURES')
 b.close()
