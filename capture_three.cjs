const fs=require('fs'), path=require('path'), {spawn}=require('child_process');
const folder=path.resolve(__dirname,'../整合版三份报告截图');
const python=path.resolve(__dirname,'../../.conda/python.exe');
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const wait=ms=>new Promise(r=>setTimeout(r,ms));
const server=spawn(python,['-c',"from server import app; app.run(host='127.0.0.1',port=5063,debug=False,threaded=True,use_reloader=False)"],{cwd:__dirname,windowsHide:true,stdio:'ignore'});
const browser=spawn(chrome,['--headless=new','--disable-gpu','--no-first-run','--remote-debugging-port=9225',`--user-data-dir=${path.join(folder,'chrome_profile')}`,'about:blank'],{windowsHide:true,stdio:'ignore'});
async function ready(url){for(let i=0;i<60;i++){try{let r=await fetch(url);if(r.ok)return r}catch{} await wait(500)}throw Error('service unavailable '+url)}
async function main(){
 await ready('http://127.0.0.1:5063/api/health');
 const page=await (await ready('http://127.0.0.1:9225/json/new?about:blank')).json().catch(()=>null);
}
async function run(){
 await ready('http://127.0.0.1:5063/api/health'); await ready('http://127.0.0.1:9225/json/version');
 const page=await (await fetch('http://127.0.0.1:9225/json/new?about:blank',{method:'PUT'})).json();
 const ws=new WebSocket(page.webSocketDebuggerUrl); await new Promise((a,b)=>{ws.onopen=a;ws.onerror=b});
 let id=0;const pending=new Map(); ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id&&pending.has(m.id)){const p=pending.get(m.id);pending.delete(m.id);m.error?p.reject(Error(m.error.message)):p.resolve(m.result)}};
 function call(method,params={}){return new Promise((resolve,reject)=>{const n=++id;pending.set(n,{resolve,reject});ws.send(JSON.stringify({id:n,method,params}))})}
 async function evaluate(expression){const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(r.exceptionDetails.text);return r.result.value}
 await call('Page.enable');await call('Runtime.enable');await call('Emulation.setDeviceMetricsOverride',{width:1400,height:1100,deviceScaleFactor:1,mobile:false});await call('Page.navigate',{url:'http://127.0.0.1:5063/'});await wait(3000);
 for(const item of JSON.parse(fs.readFileSync(path.join(folder,'清单.json'),'utf8'))){
  if(item.status!=='completed'){console.log(item.name,'not completed');continue}
  const task=JSON.parse(fs.readFileSync(path.join(folder,item.name+'.json'),'utf8'));
  const cache={version:1,items:[{kind:'message',role:'user',text:task.goal},{kind:'task'}],task};
  await evaluate(`localStorage.setItem('optilab.workspace.v1',${JSON.stringify(JSON.stringify(cache))})`);await call('Page.reload');await wait(3000);
  const rect=await evaluate(`(()=>{const r=document.querySelector('.analysis-report');if(!r)return null;for(let n=document.querySelector('#conversation');n;n=n.parentElement){n.style.height='auto';n.style.maxHeight='none';n.style.overflow='visible'}document.documentElement.style.height='auto';document.body.style.height='auto';document.body.style.overflow='visible';const b=r.getBoundingClientRect();return {x:b.x+scrollX,y:b.y+scrollY,width:b.width,height:b.height,source:r.querySelector('.report-source')?.textContent}})()`);
  if(!rect)throw Error(item.name+' report missing');
  const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip:{x:Math.max(0,rect.x-12),y:Math.max(0,rect.y-12),width:Math.min(1400,rect.width+24),height:rect.height+24,scale:1}});
  fs.writeFileSync(path.join(folder,item.name+'.png'),Buffer.from(shot.data,'base64'));console.log(item.name,rect.source,Math.round(rect.height));
 }
 ws.close();
}
run().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>{browser.kill();server.kill()});
