/* Separate teaching workspace. Never reads or changes measurement task storage. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const state = {modules:[], module:null, term:null, history:[], busy:false, controller:null, generation:0};
  const storageKey='optilab.learning.v1';
  let termTrigger=null,guideTrigger=null,guideMode='learning';
  const welcome='你好，我是小光。可以先选一个模块，或直接问我一个光学问题。\n需要使用指南时，点击「新手教程」，或回复“教程”。';
  const guides={
    learning:[['选择学习模块','从六张卡片了解各模块测量什么、基本原理是什么。无需先上传图片。'],['按需查阅名词','点击绿色名词方块，在侧栏查看概念定义、核心图解与延伸阅读；关闭后继续浏览原位置。'],['把疑问交给小光','点击“向小光追问”，围绕当前名词继续讨论。准备好后，可返回像质测评进行实验。']],
    measure:[['说明检测目标','在测评页输入想研究的内容，例如“测清晰度”。不确定时先了解所需测试材料；高级工具可以手动选择模块。'],['上传合适材料','上传对应测试图。标定需要多张不同姿态的棋盘格；确认角点数与方格尺寸。具体以模块提示为准。'],['发送并核对结果','点击发送，观察执行记录。先核对选区、检测图和曲线，再阅读数值和报告，不把执行完成当作光学合格。'],['追问、复测与导出','可追问指标含义并下载报告或结果包。需要补图时按任务提示操作；更换检测目标时使用“新任务”。']]
  };
  function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;}
  function persist(){try{sessionStorage.setItem(storageKey,JSON.stringify({module:state.module?.id||'',term:state.term?.id||'',history:state.history.slice(-24)}));}catch(_){/* Storage is optional. */}}
  function restore(){try{
    const cached=JSON.parse(sessionStorage.getItem(storageKey)||'{}');
    state.module=state.modules.find(m=>m.id===cached.module)||null;
    state.term=state.module?.terms.find(t=>t.id===cached.term)||null;
    if(Array.isArray(cached.history))state.history=cached.history.filter(t=>t&&['user','assistant'].includes(t.role)&&typeof t.content==='string').slice(-24).map(t=>({role:t.role,content:t.content.slice(0,4000),label:typeof t.label==='string'?t.label.slice(0,100):''}));
  }catch(_){state.history=[];}}
  function updateContext(){ $('assistant-context').textContent='当前主题：'+(state.module?state.module.title+(state.term?' · '+state.term.name:''):'像质学习入门'); }
  function message(role,content,label){
    const node=el('div','lc-chat-message');node.dataset.role=role;
    if(label)node.append(el('small','',label));
    // Render only inline emphasis; all other model text remains text, never HTML.
    const emphasis=/\*\*([^*\n]+)\*\*/g;let last=0;
    for(const match of content.matchAll(emphasis)){
      node.append(document.createTextNode(content.slice(last,match.index)),el('strong','',match[1]));last=match.index+match[0].length;
    }
    node.append(document.createTextNode(content.slice(last)));
    $('learning-chat').append(node);$('learning-chat').scrollTop=$('learning-chat').scrollHeight;
  }
  function addTurn(role,content,label=''){
    state.history.push({role,content,label});state.history=state.history.slice(-24);persist();
    renderChat();
  }
  function renderChat(){
    $('learning-chat').replaceChildren();
    if(!state.history.length)message('assistant',welcome,'小光 · 导学');
    for(const turn of state.history)message(turn.role,turn.content,turn.label);
  }
  function setTopic(module,term=null){state.module=module;state.term=term;updateContext();persist();}
  function openAssistant(){
    $('assistant-panel').hidden=false;$('assistant-launch').setAttribute('aria-expanded','true');
    updateContext();$('learning-question').focus();
  }
  function closeAssistant(){ $('assistant-panel').hidden=true;$('assistant-launch').setAttribute('aria-expanded','false');$('assistant-launch').focus(); }
  function openTerm(module,term,trigger){
    termTrigger=trigger;setTopic(module,term);
    $('term-module').textContent=module.number+' / '+module.title;
    $('term-title').textContent=term.name;$('term-definition').textContent=term.definition;
    $('term-visual').src=term.visual.src;$('term-visual').alt=term.visual.alt;
    $('term-visual-link').href=term.visual.src;$('term-visual-link').setAttribute('aria-label','查看'+term.name+'图解大图');
    $('term-caption').textContent=term.visual.caption;
    $('term-caption').hidden=!term.visual.caption;
    $('term-sources').replaceChildren();
    for(const source of term.sources||module.sources){const a=el('a','',source.title+' ↗');a.href=source.url;a.target='_blank';a.rel='noopener noreferrer';$('term-sources').append(a);}
    $('term-dialog').showModal();$('term-close').focus();
  }
  function renderModules(){
    const query=$('learning-search').value.trim().toLowerCase();
    const shown=state.modules.filter(m=>[m.title,m.en,m.topic,...m.terms.map(t=>t.name)].join(' ').toLowerCase().includes(query));
    $('module-grid').replaceChildren();
    for(const m of shown){
      const card=el('article','lc-module-card');card.dataset.module=m.id;
      const top=el('div','lc-card-top');top.append(el('span','lc-card-number',m.number),el('span','lc-card-topic',m.topic));
      const title=el('h3','',m.title);title.id='module-'+m.id;card.setAttribute('aria-labelledby',title.id);
      const terms=el('div','lc-terms');terms.setAttribute('aria-label',m.title+'关键名词');
      for(const term of m.terms){
        const b=el('button','lc-term-chip',term.name);b.type='button';b.setAttribute('aria-haspopup','dialog');
        b.dataset.match=String(Boolean(query&&term.name.toLowerCase().includes(query)));
        b.addEventListener('click',()=>openTerm(m,term,b));terms.append(b);
      }
      const copy=el('div','lc-module-copy');copy.append(el('h4','','测量什么'),el('p','',m.purpose),el('h4','','基本原理'),el('p','',m.principle));
      const foot=el('div','lc-card-footer');const ask=el('button','lc-topic-ask','请小光讲解 ↗');ask.type='button';
      ask.addEventListener('click',()=>{setTopic(m);openAssistant();$('learning-question').value='请简要介绍'+m.title+'的测量原理。';});
      foot.append(el('span','lc-course',m.course),ask);
      card.append(top,title,el('p','lc-module-en',m.en),terms,copy,foot);$('module-grid').append(card);
    }
    $('learning-empty').hidden=shown.length>0||!state.modules.length;
    $('search-clear').hidden=!query;$('search-status').textContent=query?'找到'+shown.length+'个相关模块':'共六个学习模块，点击名词查看解释。';
  }
  function clearSearch(){ $('learning-search').value='';renderModules();$('learning-search').focus(); }
  function showGuide(mode='learning'){
    guideMode=mode;
    for(const key of ['learning','measure']){
      $('guide-'+key).setAttribute('aria-selected',String(key===mode));$('guide-'+key).tabIndex=key===mode?0:-1;
    }
    $('tutorial-steps').setAttribute('aria-labelledby','guide-'+mode);$('tutorial-steps').replaceChildren();
    guides[mode].forEach(([title,copy],i)=>{
      const row=el('section','lc-guide-step'),body=el('div');body.append(el('h3','',title),el('p','',copy));row.append(el('span','lc-step-index','0'+(i+1)),body);$('tutorial-steps').append(row);
    });
    $('tutorial-note').textContent=mode==='learning'?'知识卡与教程无需在线模型，即可阅读。':'本指南仅介绍操作，不会自动上传图片或启动检测。';
    $('tutorial-action').textContent=mode==='learning'?'开始认识模块':'前往像质测评';
  }
  function openGuide(mode='learning'){
    guideTrigger=document.activeElement;showGuide(mode);
    if(!$('tutorial-dialog').open)$('tutorial-dialog').showModal();$('guide-'+mode).focus();
  }
  function localLesson(module=state.module,term=state.term){
    if(term)return term.name+'\n'+term.definition+'\n\n阅读提示：'+term.note;
    if(module)return module.title+'\n'+module.purpose+'\n\n基本原理：'+module.principle;
    return '可以先选择六个模块中的一个，阅读测量对象与原理，再点击名词。输入“教程”可查看简要操作指南。';
  }
  function setBusy(busy){state.busy=busy;$('learning-send').disabled=busy;$('chat-status').textContent=busy?'小光正在组织讲解…':'Enter 发送 · Shift + Enter 换行';}
  async function sendQuestion(event){
    if(event)event.preventDefault();
    if(state.busy)return;
    const input=$('learning-question'),text=input.value.trim();
    if(!text)return;
    if(text.length>2000){$('chat-status').textContent='问题请控制在2000字以内。';return;}
    input.value='';
    if(/^(教程|新手教程|使用教程|操作指南|软件教程|帮助)[。！!？?\s]*$/.test(text)){
      addTurn('user',text);addTurn('assistant','已打开新手教程，可选择“学习中心怎么用”或“测评软件怎么用”。','本地操作指南');openGuide(text.includes('软件')?'measure':'learning');return;
    }
    const module=state.module,term=state.term,history=state.history.slice(-12).map(t=>({role:t.role,content:t.content.slice(0,2000)}));
    const label=module?module.title+(term?' · '+term.name:''):'像质学习入门';
    addTurn('user',text);setBusy(true);
    const generation=++state.generation,controller=new AbortController();state.controller=controller;
    const timer=setTimeout(()=>controller.abort(),50000);
    try{
      const response=await fetch('/api/learn/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text,module:module?.id||'',term:term?.id||'',history}),signal:controller.signal});
      const data=await response.json();
      if(!response.ok||typeof data.reply!=='string')throw new Error('unavailable');
      if(generation===state.generation)addTurn('assistant',data.reply,(data.method==='lesson'?'本地知识卡 · ':'小光 · ')+label);
    }catch(_){
      if(generation===state.generation)addTurn('assistant','在线讲解暂不可用，先查看当前主题的知识卡：\n\n'+localLesson(module,term),'本地知识卡 · '+label);
    }finally{
      clearTimeout(timer);if(generation===state.generation){setBusy(false);state.controller=null;}
    }
  }
  async function load(){
    $('learning-error').hidden=true;
    try{
      const response=await fetch('/data/learning.json');if(!response.ok)throw new Error('content unavailable');
      const data=await response.json();if(!Array.isArray(data.modules)||data.modules.length!==6)throw new Error('content invalid');
      state.modules=data.modules;restore();renderModules();renderChat();updateContext();
    }catch(_){$('learning-error').hidden=false;}
  }
  $('learning-search').addEventListener('input',renderModules);
  $('search-clear').addEventListener('click',clearSearch);$('empty-clear').addEventListener('click',clearSearch);
  $('content-retry').addEventListener('click',load);
  for(const id of ['term-close','term-done'])$(id).addEventListener('click',()=>$('term-dialog').close());
  $('term-dialog').addEventListener('close',()=>{if(termTrigger?.isConnected)termTrigger.focus();});
  $('term-ask').addEventListener('click',()=>{
    $('term-dialog').close();openAssistant();$('learning-question').value='请进一步解释'+state.term.name+'，并举一个例子。';requestAnimationFrame(()=>$('learning-question').focus());
  });
  $('tutorial-open').addEventListener('click',()=>openGuide());$('chat-guide').addEventListener('click',()=>openGuide());
  $('tutorial-close').addEventListener('click',()=>$('tutorial-dialog').close());
  $('tutorial-dialog').addEventListener('close',()=>{if(guideTrigger?.isConnected)guideTrigger.focus();});
  for(const mode of ['learning','measure']){
    $('guide-'+mode).addEventListener('click',()=>showGuide(mode));
    $('guide-'+mode).addEventListener('keydown',event=>{
      if(['ArrowLeft','ArrowRight','Home','End'].includes(event.key)){event.preventDefault();const next=event.key==='Home'?'learning':event.key==='End'?'measure':guideMode==='learning'?'measure':'learning';showGuide(next);$('guide-'+next).focus();}
    });
  }
  $('tutorial-action').addEventListener('click',()=>{
    if(guideMode==='measure'){location.assign('/');return;}
    $('tutorial-dialog').close();$('module-grid').focus();$('module-grid').scrollIntoView({block:'start',behavior:'auto'});
  });
  $('assistant-launch').addEventListener('click',()=>{$('assistant-panel').hidden?openAssistant():closeAssistant();});
  $('welcome-chat').addEventListener('click',openAssistant);$('assistant-close').addEventListener('click',closeAssistant);
  $('learning-chat-form').addEventListener('submit',sendQuestion);
  $('learning-question').addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();sendQuestion();}});
  $('assistant-panel').addEventListener('keydown',event=>{if(event.key==='Escape'&&!$('tutorial-dialog').open){event.preventDefault();closeAssistant();}});
  $('chat-example').addEventListener('click',()=>{$('learning-question').value=state.term?'请用一个例子解释'+state.term.name+'。':state.module?'请用一个例子介绍'+state.module.title+'。':'请举例说明像质测评可以研究什么。';$('learning-question').focus();});
  $('chat-clear').addEventListener('click',()=>{
    ++state.generation;state.controller?.abort();state.controller=null;setBusy(false);state.history=[];persist();renderChat();
  });
  load();
})();
