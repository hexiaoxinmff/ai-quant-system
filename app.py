import os, subprocess, threading, time, json
from http.server import BaseHTTPRequestHandler, HTTPServer
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=os.path.dirname(os.path.abspath(__file__))
QS=os.path.join(ROOT,"quant-system")
def run(cmd):
    with open(os.path.join(QS,"paper","paper.log"),"a") as f:
        subprocess.run(["python3","paper/paper.py",cmd],cwd=QS,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
def scheduler():
    done=set()
    while True:
        now=datetime.now(ZoneInfo("Asia/Shanghai"))
        key=now.strftime("%Y-%m-%d")
        if now.weekday()<5:
            for hh,mm,cmd in [(17,30,"execute"),(17,40,"signal"),(19,30,"execute"),(19,40,"signal")]:
                tag=f"{key}-{hh}:{mm}-{cmd}"
                if now.hour==hh and now.minute==mm and tag not in done:
                    done.add(tag)
                    try: run(cmd)
                    except Exception as e: print("run failed",cmd,e,flush=True)
        time.sleep(20)
threading.Thread(target=scheduler,daemon=True).start()
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            led=json.load(open(os.path.join(QS,"paper","ledger.json")))
            body=f"ETF paper trading running\ncash={led.get('cash')} last_nav={led.get('last_nav')} last_mark={led.get('last_mark_date')} status={led.get('circuit_breaker',{}).get('status')}\n"
        except Exception as e:
            body=f"ETF paper trading running (ledger unreadable: {e})\n"
        b=body.encode(); self.send_response(200); self.send_header("Content-Type","text/plain; charset=utf-8"); self.send_header("Content-Length",str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self,*a): pass
HTTPServer(("127.0.0.1",int(os.environ.get("PORT","8000"))),H).serve_forever()
