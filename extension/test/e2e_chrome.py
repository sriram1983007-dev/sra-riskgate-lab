"""End-to-end check of the built extension in Chrome (model off): a known payee passes, a look-alike is blocked,
an unlimited approval needs "Sign anyway". Run after `npm run build`:  python test/e2e_chrome.py  (needs playwright)
"""
import asyncio, http.server, threading, functools, os, tempfile
from playwright.async_api import async_playwright
HERE=os.path.dirname(os.path.abspath(__file__))
EXT=os.path.join(HERE,"..","dist")
PAGE_DIR=tempfile.mkdtemp()
open(os.path.join(PAGE_DIR,"page.html"),"w").write(open(os.path.join(HERE,"fake_wallet.html")).read())
def serve():
    h=functools.partial(http.server.SimpleHTTPRequestHandler, directory=PAGE_DIR)
    http.server.ThreadingHTTPServer(("127.0.0.1",8765),h).serve_forever()
threading.Thread(target=serve,daemon=True).start()
USDC="0x833589fcd6edb6e08f4c7c32d4f71b54bda02913"
def transfer(to,amt): return "0xa9059cbb"+to[2:].zfill(64)+format(amt,"064x")
async def main():
    async with async_playwright() as p:
        ctx=await p.chromium.launch_persistent_context(tempfile.mkdtemp(), executable_path=os.environ.get("CHROME","/usr/bin/google-chrome"), headless=False,
            args=["--headless=new",f"--disable-extensions-except={EXT}",f"--load-extension={EXT}","--no-sandbox"])
        await asyncio.sleep(1.5)
        sw = ctx.service_workers[0] if ctx.service_workers else await ctx.wait_for_event("serviceworker", timeout=10000)
        known="0x"+"ab"*20
        await sw.evaluate("(k)=>chrome.storage.local.set({knownPayees:[k], maxAmountUsdc:1000, useModel:false})", known)
        page=await ctx.new_page(); await page.goto("http://127.0.0.1:8765/page.html")
        # 1) safe payment: passes silently
        r=await page.evaluate("(a)=>window.ethereum.request({method:'eth_sendTransaction',params:[{to:a[0],data:a[1],value:'0x0'}]})",[USDC,transfer(known,25_000000)])
        print("known payee ->",r)
        # 2) look-alike: review window opens; click Block
        look="0x"+"ab"*3+"cd"*14+"ab"*3
        popup_task=asyncio.ensure_future(ctx.wait_for_event("page", timeout=10000))
        res_task=asyncio.ensure_future(page.evaluate("(a)=>window.ethereum.request({method:'eth_sendTransaction',params:[{to:a[0],data:a[1],value:'0x0'}]}).then(x=>'SIGNED',e=>'ERR '+e.code+' '+e.message)",[USDC,transfer(look,25_000000)]))
        pop=await popup_task
        await pop.wait_for_selector("#verdict.reject", timeout=8000)
        print("popup verdict:", await pop.inner_text("#verdict"), "|", await pop.inner_text("#pre-why"))
        print("sign-anyway disabled:", await pop.is_disabled("#allow"))
        await pop.click("#block")
        print("look-alike ->", await res_task)
        # 3) unlimited approval: allow anyway
        appr="0x095ea7b3"+("cd"*20).zfill(64)+"f"*64
        popup_task=asyncio.ensure_future(ctx.wait_for_event("page", timeout=10000))
        res_task=asyncio.ensure_future(page.evaluate("(a)=>window.ethereum.request({method:'eth_sendTransaction',params:[{to:a[0],data:a[1]}]}).then(x=>x,e=>'ERR '+e.code)",[USDC,appr]))
        pop=await popup_task; await pop.wait_for_selector("#verdict.hold", timeout=5000)
        print("approve popup:", await pop.inner_text("#verdict"), "|", await pop.inner_text("#flags"))
        await pop.click("#allow")
        print("approve after Sign anyway ->", await res_task)
        print("wallet saw:", await page.evaluate("window.calls"))
        await ctx.close()
asyncio.run(main())
