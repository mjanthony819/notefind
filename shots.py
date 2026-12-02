import sys, threading, time, subprocess, json
sys.path.insert(0,'.')
import app as A
from flask import request, Response
@A.app.route('/demo')
def demo():
    q=request.args.get('q','')
    html=A.render_template('index.html')
    js="<script>(async()=>{if(%s){$('sample').click();await new Promise(r=>setTimeout(r,500));$('q').value=%s;$('go').click();}})()</script>"%(json.dumps(bool(q)),json.dumps(q))
    return Response(html.replace('</body>',js+'</body>'))
threading.Thread(target=lambda:A.app.run(port=5056),daemon=True).start(); time.sleep(3)
qs={'home':'','a':'What does RuBisCO do?','b':'Where does glycolysis happen?','c':'Who won the 2018 football world cup?'}
for n,q in qs.items():
    subprocess.run(['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--hide-scrollbars','--window-size=1280,1000','--virtual-time-budget=15000','--screenshot=/downloads/notefind/%s.png'%n,'http://localhost:5056/demo?q='+q.replace(' ','%20')],capture_output=True)
# direct API check
c=A.app.test_client(); notes=open('static/sample_notes.txt').read()
for q in qs.values():
    if q: r=c.post('/ask',json={'notes':notes,'question':q}).get_json(); print(q,'|',r['answerable_prob'],r['abstained'],'|',r['results'][0]['best_sentence'][:90])
