from pathlib import Path
from playwright.sync_api import sync_playwright
import os, shutil, tempfile
os.chdir(Path(__file__).resolve().parents[2])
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
    assert page.locator('article').count()==65
    assert page.locator('#ddp h1').inner_text().startswith('第 2 周选修')
    assert page.locator('#labs_ddp_py h1').inner_text()=='labs/ddp.py'
    assert page.evaluate("""Array.from(document.querySelectorAll('a[href^="#"]')).every(el=>document.getElementById(el.hash.slice(1).split(':')[0]))""")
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
    page.click('nav [href="#trace"]')
    page.locator('#pages').fill('4')
    assert '57.02%' in page.inner_text('#chart')
    page.click('nav [href="#cards"]')
    assert page.locator('details').count()==24
    page.locator('summary').first.click()
    assert page.locator('details[open]').count()==1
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
        w=page.evaluate('document.documentElement.scrollWidth')
        assert w<=390, (slug,w)
    print('errors',errs)
    assert not errs
    server.shutdown();server.server_close()
    b.close()
