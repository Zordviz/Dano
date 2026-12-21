"""Functional browser test against real ASGI responses. No external server needed."""
import os,sys,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from fastapi.testclient import TestClient
from app import app

out=Path(os.environ.get("PROPER_SHOTS","screens"))
out.mkdir(exist_ok=True)
with TestClient(app) as api, sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.environ.get('CHROME'),headless=True,args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'])
    p=browser.new_page(viewport={'width':1366,'height':768})
    errors=[]
    p.set_default_timeout(4500)
    p.on('pageerror',lambda e: errors.append(str(e)))
    p.on('console',lambda e: errors.append(e.text) if e.type=='error' else None)
    def serve(route):
        url=route.request.url
        if not url.startswith("http://localhost/"):
            errors.append('external request')
            return route.abort()
        r=api.get(url[len("http://localhost"):])
        if r.status_code!=200:errors.append(r.status_code)
        route.fulfill(status=r.status_code,body=r.content,content_type=r.headers.get('content-type'),headers={'Content-Security-Policy':r.headers['content-security-policy']})
    p.route('**/*',serve)
    p.goto('http://localhost/')
    p.wait_for_selector('.graph svg')
    def wait():
        p.wait_for_timeout(180)
        assert not errors,errors
        assert not p.locator('input[type=file], input[type=date]').count()
        assert p.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),p.locator('body').inner_text()[:140]
        assert 'Не удалось' not in p.locator('body').inner_text()
        assert p.locator('.graph').count()==p.locator('.graph svg').count()
        assert not p.locator('select option').evaluate_all('(arr)=>arr.some(e=>/202[234]/.test(e.text))')
    def click(area,i):
        p.locator(area+' button').nth(i).click()
        wait()
    def select(key,val):
        p.locator('select[data-key="'+key+'"]').select_option(str(val))
        wait()
    def tab(i):click('nav',i)
    for w,h in [(1366,768),(1920,1080),(820,1080),(390,844)]:
        p.set_viewport_size({'width':w,'height':h})
        for mode in [0,1]:
            click('#mode',mode)
            assert p.locator('nav button').count()==mode+3
            for i in range(3+mode):
                tab(i)
                txt=p.locator('body').inner_text()
                assert 'Настройки' not in txt
                if not mode: assert not any(s in txt for s in ['Chronos','MAE','CatBoost','S1','Экспериментальная','Сбросить'])
                if not mode:
                    assert ('Деньги или вовлечённость?' in txt)==(i==0)
                    if i==2:
                        assert 'Очередь с ожиданием до 1 дня' in txt
                        for hits in (245,254,253): assert f'{hits} ·' in txt
                elif i==2:
                    # The first day has both single- and double-digit percentages.
                    tracks=p.locator('.prob').evaluate_all('els => els.map(el => el.getBoundingClientRect().left)')
                    assert len(tracks)>1 and max(tracks)-min(tracks)<0.5,tracks
                elif i==3:
                    assert p.locator('select[data-key=wait]').input_value()=='1'
                    for hits in (245,254,253): assert f'{hits} ·' in txt
                p.evaluate('window.scrollTo(0,0)')
                p.screenshot(path=str(out/f'{w}_{mode}_{i}.png'),full_page=True)
                if i==2 and mode: assert p.locator('select[data-key=track]').input_value()=='A'
        print('OK layout',w,flush=True)
    p.set_viewport_size({'width':1366,'height':768})
    tab(0)
    for j in [1,2,3,4,0]:click('.switch',j)
    select('dateMonth','2025-07')
    select('date',0)
    select('group','6')
    tab(1)
    for date in ['2025-07','2025-12','2026-01','2026-05','2026-06','2026-08','2026-10','2026-11']:
        select('originMonth',date)
        if date=='2025-07':
            select('origin',1)
            assert p.locator('option[value=chronos]').count()==0
        else:assert p.locator('option[value=chronos]').count()==1
        for h in [1,3,7,14,30]:select('h',h)
    select('group','all')
    for k in ['fresh','ordinary','night','total','done','incoming']:
        select('target',k)
        for m in ['blend','chronos','correct']: select('method',m)
    select('originMonth','2025-07')
    assert p.locator('select[data-key=method]').input_value()=='auto'
    with p.expect_download() as event:p.locator('[data-export]').click()
    raw=Path(event.value.path()).read_text('utf-8-sig')
    assert 'Ожидается' in raw and 'client' not in raw
    tab(2);select('track','B');select('rankDayMonth','2026-10')
    assert p.locator('.hint').is_visible()
    tab(3);select('wait',0)
    for val in ['163','223','276']: assert val in p.locator('main').inner_text()
    select('track','A');select('wait',3)
    for val in ['293','263','294']:assert val in p.locator('main').inner_text()
    p.locator('[data-id=economy] summary').click()
    for k,v in [('unit',10000),('eff',10),('extra',250)]:
        el=p.locator(f'[data-key={k}]')
        el.fill(str(v));el.press('Tab');wait()
    assert '750 ₽' in p.locator('[data-id=economy]').inner_text()
    p.locator('[data-id=resource] summary').click()
    select('share',75)
    select('simCap',32)
    assert '293' in p.locator('main').inner_text()
    click('#mode',0)
    slider=p.locator('input[type=range]')
    slider.focus()
    for key,n in [('Home',0),('End',60),('ArrowLeft',59)]:
        slider.press(key);wait();assert f'Контактов в день · {n}' in p.locator('body').inner_text()
    b=slider.bounding_box()
    p.mouse.move(b['x']+5,b['y']+b['height']/2)
    p.mouse.down()
    p.mouse.move(b['x']+b['width']*.5,b['y']+b['height']/2,steps=8)
    p.mouse.up();wait()
    assert 28<=int(slider.input_value())<=32
    print('OK filtering, calendar, queue, scoring, slider, CSV, economics. JS errors:',errors)
    browser.close()
