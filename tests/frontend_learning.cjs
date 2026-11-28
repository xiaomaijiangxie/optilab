/* Execute the actual learning.js handlers with a minimal browser surface. */
const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('node:assert/strict');
const content=JSON.parse(fs.readFileSync(path.join(__dirname,'../dashboard/data/learning.json'),'utf8'));
const source=fs.readFileSync(path.join(__dirname,'../dashboard/js/learning.js'),'utf8');
async function boot(options={}){
  const nodes=new Map(),requests=[],memory=new Map();let context;
  class Element{
    constructor(tag='div'){this.tagName=tag;this.children=[];this.dataset={};this.attrs={};this.listeners={};this.hidden=false;this.open=false;this.value='';this._text='';this.isConnected=true;}
    set textContent(v){this._text=String(v);this.children=[];}get textContent(){return this._text+this.children.map(n=>n.textContent).join('');}
    append(...items){this.children.push(...items);}replaceChildren(...items){this.children=items;this._text='';}
    setAttribute(k,v){this.attrs[k]=v;}addEventListener(k,f){this.listeners[k]=f;}
    focus(){context.document.activeElement=this;}showModal(){this.open=true;}close(){this.open=false;this.listeners.close?.();}scrollIntoView(){}
    async fire(type,event={}){return this.listeners[type]?.({preventDefault(){},...event});}
  }
  const get=id=>{if(!nodes.has(id))nodes.set(id,new Element());return nodes.get(id);};
  context={document:{getElementById:get,createElement:t=>new Element(t),createTextNode:text=>{const e=new Element('#text');e.textContent=text;return e;},activeElement:null},sessionStorage:{getItem:k=>{if(options.brokenStorage)throw Error('blocked');return memory.get(k)||null;},setItem:(k,v)=>{if(options.brokenStorage)throw Error('blocked');memory.set(k,v);}},localStorage:{getItem(){throw Error('must not read measurement state');},setItem(){throw Error('must not alter measurement state');}},location:{assign:url=>{context.navigated=url;}},AbortController,setTimeout,clearTimeout,requestAnimationFrame:f=>f(),fetch:async(url,init)=>{
    if(url==='/data/learning.json')return {ok:true,json:async()=>content};
    requests.push({url,payload:JSON.parse(init.body)});
    if(options.networkError)throw Error('network unavailable');
    if(options.deferred)return new Promise(resolve=>{context.reply=reply=>resolve({ok:true,json:async()=>({reply,method:'llm'})});});
    return {ok:true,json:async()=>({reply:options.reply||'教学回答',method:'llm'})};
  }};
  vm.createContext(context);vm.runInContext(source,context);await new Promise(resolve=>setImmediate(resolve));
  return {get,requests,memory,context,async send(text){get('learning-question').value=text;await get('learning-chat-form').fire('submit');}};
}
const cases=[];const test=(name,run)=>cases.push([name,run]);
test('six cards: clickable terms precede measurement purpose and principle',async()=>{
  const b=await boot();assert.equal(b.get('module-grid').children.length,6);
  for(const card of b.get('module-grid').children){assert.equal(card.children[3].children.length,5);assert.match(card.children[4].textContent,/测量什么.*基本原理/);}
});
test('term chip opens definition and passes module/term into follow-up',async()=>{
  const b=await boot();await b.get('module-grid').children[0].children[3].children[2].fire('click');
  assert.equal(b.get('term-title').textContent,'MTF50');assert.equal(b.get('term-dialog').open,true);
  assert.equal(b.get('term-visual').src,'/photo/learning/mtf50.png');assert.match(b.get('term-caption').textContent,/交点/);
  await b.get('term-ask').fire('click');assert.equal(b.get('term-dialog').open,false);
  await b.send('请解释');assert.equal(b.requests[0].payload.module,'sfr');assert.equal(b.requests[0].payload.term,'mtf50');
});
test('search, zero results and clear restore all cards',async()=>{
  const b=await boot();b.get('learning-search').value='Gamma';await b.get('learning-search').fire('input');assert.equal(b.get('module-grid').children.length,1);
  b.get('learning-search').value='not-a-term';await b.get('learning-search').fire('input');assert.equal(b.get('learning-empty').hidden,false);
  await b.get('empty-clear').fire('click');assert.equal(b.get('module-grid').children.length,6);
});
test('reference white explains the baseline and uses its focused reading source',async()=>{
  const b=await boot();await b.get('module-grid').children[1].children[3].children[3].fire('click');
  assert.match(b.get('term-definition').textContent,/什么颜色算白/);
  assert.equal(b.get('term-sources').children[0].href,'https://www.w3.org/TR/css-color-4/#lab-colors');
  assert.equal(b.get('term-caption').textContent,'');assert.equal(b.get('term-caption').hidden,true);
});
test('tutorial keyword is local and software tab has four steps',async()=>{
  const b=await boot();await b.send('教程');assert.equal(b.requests.length,0);assert.equal(b.get('tutorial-dialog').open,true);
  await b.get('guide-measure').fire('click');assert.equal(b.get('tutorial-steps').children.length,4);
  await b.get('tutorial-action').fire('click');assert.equal(b.context.navigated,'/');
});
test('follow-up history is bounded and separate from measurement storage',async()=>{
  const b=await boot();for(let i=0;i<15;i++)await b.send('问题'+i);
  assert.equal(b.requests.at(-1).payload.history.length,12);assert.ok(JSON.stringify(b.requests.at(-1)).includes('问题13'));
  assert.equal([...b.memory.keys()].join(','),'optilab.learning.v1');
});
test('model emphasis is rendered safely; markup remains literal text',async()=>{
  const b=await boot({reply:'**定义** <img src=x onerror=alert(1)>'});await b.send('解释');
  const reply=b.get('learning-chat').children.at(-1);assert.ok(reply.children.some(n=>n.tagName==='strong'));
  assert.match(reply.textContent,/<img src=x/);assert.ok(!reply.children.some(n=>n.tagName==='img'));
});
test('clear while pending prevents late reply restoring cleared history',async()=>{
  const b=await boot({deferred:true});const pending=b.send('旧问题');await new Promise(resolve=>setImmediate(resolve));
  await b.send('重复点击');assert.equal(b.requests.length,1);await b.get('chat-clear').fire('click');
  b.context.reply('迟到答案');await pending;assert.ok(!b.get('learning-chat').textContent.includes('迟到答案'));assert.equal(b.get('learning-send').disabled,false);
});
test('network failure leaves local lesson and re-enables send',async()=>{
  const b=await boot({networkError:true});await b.get('module-grid').children[3].children[3].children[1].fire('click');
  await b.send('解释Gamma');assert.match(b.get('learning-chat').textContent,/在线讲解暂不可用/);assert.match(b.get('learning-chat').textContent,/Gamma/);assert.equal(b.get('learning-send').disabled,false);
});
test('storage restrictions do not block static learning and tutorial',async()=>{
  const b=await boot({brokenStorage:true});assert.equal(b.get('module-grid').children.length,6);await b.send('教程');assert.equal(b.get('tutorial-dialog').open,true);
});
(async()=>{let failed=0;for(const [name,run] of cases){try{await run();console.log('PASS',name);}catch(e){failed++;console.error('FAIL',name,e);}}console.log(`${cases.length-failed}/${cases.length} passed`);process.exitCode=failed?1:0;})();
