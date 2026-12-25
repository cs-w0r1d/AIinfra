from pathlib import Path
from playwright.sync_api import sync_playwright
import os, shutil, sys, tempfile
os.chdir(Path(__file__).resolve().parents[2])
sys.path.insert(0, str(Path('labs').resolve()))
import context

shots=Path(tempfile.mkdtemp(prefix='aiinfra-book-'))
print(shots)
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium'))
    page=b.new_page(viewport={"width":1280,"height":850})
    errs=[]
    page.on('pageerror',lambda e:errs.append(str(e)))
    page.set_default_timeout(10000)
    import http.server,threading
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),http.server.SimpleHTTPRequestHandler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    page.goto('http://127.0.0.1:'+str(server.server_port)+'/course.html')
    page.wait_for_timeout(250)
    print('errors',errs)
    page.screenshot(path=shots/'course-desktop.png')
    assert page.locator('article:visible').count()==1
    print('diagrams',page.evaluate('''Array.from(document.querySelectorAll("figure img")).map(el=>[el.naturalWidth,el.naturalHeight])'''))
    assert page.evaluate('''Array.from(document.querySelectorAll("figure img")).every(el=>el.naturalHeight>0)''')
    docs = list(Path("docs").glob("*.md"))
    assert page.locator('article').count()==191
    assert page.locator('.intuition').count()==len(docs)
    expected = sum(p.read_text(encoding="utf-8").splitlines().count('$$') for p in docs) // 2
    assert expected >= 83 and page.locator('.formula .katex math').count()==expected
    assert page.evaluate("""async () => {
        await document.fonts.load("16px KaTeX_Main");
        await document.fonts.ready;
        return document.fonts.check('16px KaTeX_Main') &&
            [...document.fonts].every(f=>f.status!=='error')
    }""")
    assert page.locator('article[id^=starters_][id$=_starter_py]').count()==11
    assert page.locator('article[id^=gpu_labs_]').count()==8
    assert page.locator('figure img').count()==61
    assert page.locator('#ddp h1').inner_text().startswith('第 2 周选修')
    assert page.locator('#labs_ddp_py h1').inner_text()=='labs/ddp.py'
    assert page.evaluate("""Array.from(document.querySelectorAll('a[href^="#"]')).every(el=>document.getElementById(el.hash.slice(1).split(':')[0]))""")
    route = page.locator('#joint')
    for prefix in ('00-01-', '00-02-', '00-03-', '00-04-', '07-09-', '07-10-', '07-11-', '07-12-'):
        assert route.locator(f'a[href*="/LLM/blob/main/docs/{prefix}"]').count() == 1, prefix
    assert '只选一套实验' in route.text_content()
    assert '--op matmul' in page.locator('#hardware').text_content()
    assert 'tl.dot(' in page.locator('#gpu_labs_triton_ops_py').text_content()
    for name in ('sm','context','kv','decode','microscale','rollout'):
        chapter=page.locator(f'article[id="{name}"]')
        assert chapter.locator('.formula').count() >= 1, name
        assert chapter.locator(f'a[href="#labs_{name}_py"]').count(), name
        assert chapter.locator(f'a[href="#tests_test_{name}_py"]').count(), name
    page.click('nav a[href="#context"]')
    for split in (16, 12, 8, 4):
        page.select_option('#cpLengths',str(split))
        lengths=[split] if split==16 else [split,16-split]
        for layout in context.LAYOUTS:
            page.select_option('#cpLayout',layout)
            counts=context.work(lengths,2,layout)
            for rank,(local,remote) in enumerate(counts):
                assert f'{local} + {remote} = {local+remote} 对' in page.locator(
                    '#cpCounts p').nth(rank).inner_text()
            assert page.locator('#cpGrid .cpPeer').count()==sum(row[1] for row in counts)
            assert page.locator('#cpGrid .cpLocal').count()==sum(row[0] for row in counts)
            assert page.inner_text('#cpCounts strong').endswith(str(sum(map(max,zip(*counts)))))
    assert page.locator('.chapter-toc').count()==9
    assert page.locator('#studio a[href^="#labs_deep"]').count()==9
    for chapter in range(9):
        page.click(f'nav a[href="#{chapter:02d}"]')
        article=page.locator(f'article[id="{chapter:02d}"]')
        for mode in (1,2,3):
            article.locator(f'button[data-mode="{mode}"]').click()
            visible=article.locator(':scope > [data-band]:visible').evaluate_all(
                "(nodes)=>Array.from(new Set(nodes.map(n=>+n.dataset.band))).sort()")
            assert visible==list(range(1,mode+1)),(chapter,mode,visible)
    page.click('nav a[href="#00"]')
    page.click('article[id="00"] [data-mode="1"]')
    page.reload()
    assert page.locator('body').get_attribute('data-reading')=='1'
    page.click('article:visible .chapter-toc summary')
    page.locator('article:visible .chapter-toc a').filter(has_text='5.5 用一个').click()
    page.wait_for_selector('article:visible h3[data-band="3"]:visible')
    assert page.locator('body').get_attribute('data-reading')=='3'
    page.locator('article:visible .intuition').screenshot(path=shots/'intuition.png')
    page.locator('article:visible .formula').last.screenshot(path=shots/'math.png')
    page.click('nav a[href="#studio"]')
    assert page.locator('#studio details').count()==4
    page.locator('#studio summary').last.click()
    assert '87.07%' in page.inner_text('#studio details[open]')
    page.click('nav a[href="#00"]')
    page.locator('article:visible .chapter-toc summary').click()
    page.locator('article:visible .chapter-toc a').filter(has_text='5.5 用一个').click()
    page.wait_for_function("location.hash.startsWith('#00:s') && !document.querySelector('article:not([hidden]) .chapter-toc').open")
    page.click('#echoBest')
    assert '平均损失 0.346574' in page.inner_text('#echoValue')
    page.locator('#letterShare').fill('75')
    page.click('#echoBest')
    assert '平均损失 0.281168' in page.inner_text('#echoValue')
    page.click('nav a[href="#03"]')
    assert '37.48 ms' in page.inner_text('#timelines')
    page.locator('#windowMs').fill('0')
    assert 'DP 同机每步快 4.03' in page.inner_text('#favored')
    page.click('#atTie')
    assert '打平' in page.inner_text('#favored')
    page.locator('#placement').screenshot(path=shots/'placement.png')
    page.click('nav a[href="#08"]')
    assert '4000 万' in page.inner_text('#winner')
    page.click('#trainOnly')
    assert '8000 万' in page.inner_text('#winner')
    page.locator('#demand').fill('32')
    assert '没有可行' in page.inner_text('#winner')
    page.click('nav a[href="#README"]')
    page.click('#go')
    page.wait_for_timeout(220)
    page.locator('[data-day="1"]').check()
    page.reload()
    assert page.locator('[data-day="1"]').is_checked()
    assert page.inner_text('#count')=='1 / 56'
    page.fill('#search','KV')
    page.locator('#results a[href="#04"]').click()
    page.wait_for_timeout(200)
    assert '4.000 GiB' in page.inner_text('#memory')
    page.select_option('#heads','32')
    assert '16.000 GiB' in page.inner_text('#memory')
    page.locator('figure:visible').first.click()
    page.wait_for_timeout(250)
    page.screenshot(path=shots/'course-figure.png')
    page.click('dialog button')
    page.locator('article:visible a[href="#pictures:pic-08"]').click()
    page.wait_for_selector('#pic-08:visible')
    page.wait_for_function("Math.abs(document.getElementById('pic-08').getBoundingClientRect().y - 88) < 3")
    assert page.locator('#pictures .pic').count()==12
    assert page.locator('#pictures a[download]').count()==12
    with page.expect_download() as download:
        page.click('#pic-08 a[download]')
    assert download.value.path().read_bytes()==Path('assets/learn-04.svg').read_bytes()
    assert page.evaluate("""() => Array.from(document.querySelectorAll('#pictures .pic')).every(
        el => el.querySelector('a[download]').href===el.querySelector('img').src)""")
    # Check every option against the source and finish each question on its correct answer.
    assert page.evaluate("""() => records.quizzes.every((q,i)=>{
        const card = document.querySelectorAll('#pictures .pic')[i];
        const choices = card.querySelectorAll('.quiz button');
        const passed = q.why.every((why,j)=>{
            choices[j].click();
            return card.dataset.result===(j===q.answer?'yes':'no') &&
                   card.querySelector('.explanation').textContent.endsWith(why);
        });
        choices[q.answer].click();
        return passed;
    })""")
    page.reload()
    assert page.inner_text('.pic-score')=='已答对 12 / 12'
    page.click('#pic-08 .pic-tools a[href="#pictures"]')
    page.locator('.pic-index button').click()
    assert page.inner_text('.pic-score')=='已答对 0 / 12'
    assert page.inner_text('#count')=='1 / 56'
    page.locator('.pic-index a[href="#pictures:pic-03"]').click()
    page.locator('#pic-03 .quiz button').first.click()
    assert '货源' in page.inner_text('#pic-03 .explanation')
    page.locator('#pic-03 .quiz').screenshot(path=shots/'picture-quiz.png')
    page.click('nav [href="#trace"]')
    page.locator('#pages').fill('4')
    assert '57.02%' in page.inner_text('#chart')
    page.click('nav [href="#cards"]')
    assert page.locator('#cards details').count()==24
    page.locator('#cards summary').first.click()
    assert page.locator('#cards details[open]').count()==1
    page.click('nav [href="#parity"]')
    assert 'block2' in page.inner_text('#diverge')
    page.select_option('#fault','swap_rebuild')
    page.locator('#step').fill('2')
    assert 'kv2' in page.inner_text('#diverge')
    page.locator('#step').fill('3')
    assert '容差' in page.inner_text('#diverge')
    page.click('nav [href="#gateway"]')
    assert '14.65' in page.inner_text('#bands')
    page.click('#loose')
    assert '52.32' in page.inner_text('#bands')
    assert '无界等待' in page.inner_text('#advice')
    page.screenshot(path=shots/'gateway.png')
    page.click('nav [href="#paper04"]')
    assert '0.160' in page.inner_text('#tv')
    page.click('#sameDraft')
    assert '0.000' in page.inner_text('#tv')
    page.locator('#draftA').fill('0')
    assert '0.250' in page.inner_text('#tv')
    page.click('#omitC')
    assert 'C 4%' in page.inner_text('#distBars')
    page.locator('#sampler').screenshot(path=shots/'sampler.png')
    page.click('nav [href="#paper08"]')
    assert '8 块' in page.inner_text('#threshold')
    assert '2969' in page.inner_text('#hitInfo')
    assert '3.5883' in page.inner_text('#tradeoff')
    page.click('#slowNetwork')
    assert '148.6542' in page.inner_text('#tradeoff')
    page.click('#defaultNetwork')
    page.select_option('#workload','synthetic')
    assert '1520' in page.inner_text('#hitInfo')
    page.screenshot(path=shots/'transport.png')
    page.click('nav [href="#viva"]')
    assert page.locator('#viva details').count()==24
    page.locator('#viva summary').first.click()
    page.locator('#viva select').first.select_option('3')
    assert '合计 3 / 72' in page.inner_text('#totalMark')
    page.reload()
    assert '合计 3 / 72' in page.inner_text('#totalMark')
    page.click('nav [href="#06"]')
    page.locator('a[href^="#labs_w06_py:"]').first.click()
    page.wait_for_timeout(120)
    assert page.locator('.line.sel').count()==14
    page.set_viewport_size({"width":390,"height":844})
    page.click('#menu');page.click('#brand')
    page.wait_for_timeout(180)
    page.screenshot(path=shots/'course-mobile.png')
    assert page.locator('article:visible').get_attribute('id')=='README'
    for slug in page.locator('article').evaluate_all('(els)=>els.map(el=>el.id)'):
        page.evaluate('(id)=>location.hash=id',slug)
        page.wait_for_function('(id)=>!document.getElementById(id).hidden',arg=slug)
        if slug == 'context':
            page.locator('#cpDemo').screenshot(path=shots/'context-mobile.png')
        if slug == '08':
            page.click('#bothCosts')
            page.locator('#lifetime').screenshot(path=shots/'budget-mobile.png')
            assert '4000 万' in page.inner_text('#winner')
        if slug == 'pictures':
            page.screenshot(path=shots/'picture-mobile.png')
            page.locator('.pic-index a[href="#pictures:pic-12"]').click()
            page.locator('#pic-12 .quiz button').nth(1).click()
            assert '答对了' in page.inner_text('#pic-12 .explanation')
        w=page.evaluate('document.documentElement.scrollWidth')
        assert w<=390, (slug,w)
    print('errors',errs)
    assert not errs
    server.shutdown();server.server_close()
    b.close()
