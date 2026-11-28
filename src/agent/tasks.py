"""Bounded, resumable image-analysis tasks with observable tool execution."""
from __future__ import annotations
import copy
import json
import math
import threading
import time
import uuid
from pathlib import Path
from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename
from .config import ask_llm, is_llm_available
from .intent import recognize_intent
from .image_type import detect_image_type
from .router import route
from .registry import TOOL_BY_ID
from .orchestrator import run_analysis
from ..core.image_io import read_image
from ..report.generator import generate_report_with_metadata
from ..report.quality import assess

bp = Blueprint('tasks', __name__)
ROOT = Path(__file__).resolve().parents[2]
TASKS = {}
LOCK = threading.RLock()
LIMIT = 12
NEEDS = {'sfr':'包含清晰斜边的测试图片，或在高级工具中框选斜边 ROI', 'color':'完整且清晰的标准色卡图片', 'white_balance':'可识别的色卡或中性灰参考图片', 'distortion':'规则网格测试图片', 'step_chart':'完整的阶梯灰度测试图片', 'calibrate':'至少两张不同姿态的棋盘格图片，并确认棋盘格内角点尺寸'}

def safe(value):
    if isinstance(value, dict): return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [safe(v) for v in value]
    if hasattr(value,'tolist'): return safe(value.tolist())
    if hasattr(value,'item'): return safe(value.item())
    if isinstance(value,float) and not math.isfinite(value): return None
    if isinstance(value,(str,int,float,bool)) or value is None: return value
    return str(value)

def public(t):
    snapshot = safe({k:v for k,v in t.items() if k not in {'files','cancel','worker'}})
    if t.get('worker'): snapshot['status'] = 'running'
    return snapshot

def persist(t):
    folder=ROOT/'output'/'web'/t['session_id']
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'results.json').write_text(json.dumps(public(t),ensure_ascii=False,indent=2),encoding='utf-8')
    if t.get('report_md'): (folder/'report.md').write_text(t['report_md'],encoding='utf-8')

def event(t,kind,text):
    with LOCK:
        t['events'].append({'kind':kind,'text':text,'time':time.time()})
        persist(t)

def save_uploads(t):
    files=request.files.getlist('images')+request.files.getlist('image')
    paths=[]
    for f in files:
        folder=ROOT/'output'/'web'/t['session_id']/'inputs'
        folder.mkdir(parents=True,exist_ok=True)
        name=uuid.uuid4().hex[:8]+'_'+(secure_filename(f.filename) or 'image.png')
        path=folder/name
        f.save(path)
        # Validate each file before adding it to the task's retained inputs.
        read_image(str(path))
        paths.append(str(path))
    if paths:
        t.setdefault('files', []).extend(paths)
    return len(paths)

def options(t):
    params=json.loads(request.form.get('module_params','{}'))
    if not isinstance(params,dict): raise ValueError('高级参数必须是对象')
    for tool,values in params.items():
        if tool not in TOOL_BY_ID or not isinstance(values,dict): raise ValueError('未知工具或无效参数')
        if set(values)-set(TOOL_BY_ID[tool]['params_schema']): raise ValueError('未知工具参数')
    t['module_params']=params
    t['use_llm']=request.form.get('use_llm','true')!='false'
    t['use_vlm']=request.form.get('use_vlm','true')!='false'
    explicit=[x for x in request.form.get('tools','').split(',') if x]
    if any(x not in TOOL_BY_ID for x in explicit): raise ValueError('未知分析工具')
    t['explicit']=explicit

def checked(tool,result):
    return assess(tool, result)['status'] != 'invalid'

def decide(t,pending):
    if len(pending) == 1:
        return pending[0], '继续执行唯一剩余的检测项目', 'local'
    if t['use_llm'] and is_llm_available():
        try:
            observation={}
            for k,v in t['results'].items():
                quality=assess(k,v)
                observation[k]={'success':v.get('success'),'quality':quality,'message':v.get('message','')}
                if quality['status']!='invalid': observation[k]['metrics']=safe(v.get('metrics',{}))
            reply=ask_llm([{'role':'system','content':'你是光学分析任务规划器。根据目标和已经执行的实际结果，选择一个尚未完成的工具。只返回 JSON 对象，字段 tool 和 reason。tool 必须来自 pending。不要编造测量，不要改变用户指定的参数。'}, {'role':'user','content':json.dumps({'goal':t['goal'],'pending':pending,'observations':observation,'tools':{k:TOOL_BY_ID[k]['name_cn'] for k in pending}},ensure_ascii=False)}],max_tokens=350)
            reply=reply.strip()
            if reply.startswith('```'): reply=reply.split('\n',1)[1].rsplit('```',1)[0]
            action=json.loads(reply)
            if action.get('tool') in pending:
                return action['tool'],str(action.get('reason','按目标继续检测'))[:300],'llm'
        except Exception:
            event(t,'fallback','规划模型暂不可用，继续采用本地检测计划。')
    return pending[0],'依据目标、图片适用性和已有结果继续检测','local'

def worker(t):
    started=time.monotonic()
    try:
        event(t,'inspect','正在检查材料并识别目标。')
        if not t['files']:
            t.update(status='waiting_input',question='请上传与目标对应的测试图片；可以打开高级工具选择分析模块。')
            event(t,'question',t['question']); return
        images=[read_image(x) for x in t['files']]
        if not t['plan']:
            intent=recognize_intent(t['goal'],use_llm=t['use_llm'],use_torch=True)
            image_type=detect_image_type(images[0],use_vlm=t['use_vlm'])
            routing=route(intent,image_type)
            labels={'colorchecker':'彩色测试卡','step_chart':'灰阶测试卡','slanted_edge':'斜边','grid_pattern':'网格','chessboard':'棋盘格'}
            found=[labels.get(x,x) for x in image_type.get('features',[])]
            if found and image_type.get('confidence',0)>=0.6:
                event(t,'inspect','图片识别：'+ '、'.join(found)+'。请核对，必要时在高级工具中手动选择检测项目。')
            else:
                event(t,'inspect','图片类型未能可靠确认，请核对检测目标或在高级工具中手动选择检测项目。')
            for note in image_type.get('notes', []):
                event(t,'inspect',note)
            for warning in routing.get('warnings', []):
                if t['explicit'] and routing.get('blocked_tools'):
                    event(t,'routing','图片识别结果与部分目标不匹配；已按高级工具中的手动选择执行，请核对选区和结果。')
                    break
                event(t,'routing',warning)
            t.update(intent=intent,image_type=image_type,route=routing)
            tools=t['explicit'] or routing['tools']
            t['plan']=list(dict.fromkeys(tools))
            event(t,'plan','检测计划：'+(' → '.join(TOOL_BY_ID[k]['name_cn'] for k in t['plan']) or '需要明确检测目标'))
        if not t['plan']:
            if t.get('route', {}).get('conflicts') and t['route'].get('blocked_tools'):
                question='图片识别结果与所请求的检测不匹配。请更换图片，或核对后在高级工具中手动选择要执行的项目。'
            else:
                question='你希望检测清晰度、色彩、畸变、灰阶、白平衡，还是相机标定？请说明目标或在高级工具中选择。'
            t.update(status='waiting_input',question=question)
            event(t,'question',t['question']); return
        attempted=set()
        calls=0
        while True:
            if t['cancel']:
                t['status']='cancelled'; event(t,'stop','任务已停止，已获得的结果保留。'); break
            pending=[k for k in t['plan'] if k not in t['completed'] and k not in attempted]
            if not pending: break
            if calls>=LIMIT or time.monotonic()-started>180:
                t.update(status='waiting_input',question='本轮执行已达到限制，请检查已有结果后发送“继续”。')
                event(t,'question',t['question']); break
            tool,reason,method=decide(t,pending)
            if t['cancel']: continue
            event(t,'decision',TOOL_BY_ID[tool]['name_cn']+'：'+reason)
            if tool=='calibrate' and len(images)<2:
                t['errors'][tool]='相机标定缺少多张棋盘格图片'
                attempted.add(tool); event(t,'check','标定材料不足，保留任务等待补充。'); continue
            event(t,'tool','正在调用 '+TOOL_BY_ID[tool]['name_cn'])
            calls+=1
            folder=ROOT/'output'/'web'/t['session_id']/('run_'+str(len(t['events'])))
            out=run_analysis(images[0],[tool],output_dir=str(folder),extra_images=images,module_params=t['module_params'])
            result=out['results'].get(tool,{})
            # One conservative retry: increase search coverage, never alter measured metrics.
            params=t['module_params'].get(tool,{})
            if tool=='sfr' and result.get('success') is False and not params.get('rois') and not out['errors'] and params.get('max_rois',6)==6 and not t['cancel']:
                event(t,'retry','未找到有效斜边，扩大候选区域搜索范围重试一次。')
                retry=copy.deepcopy(t['module_params']); retry.setdefault(tool,{})['max_rois']=12
                out=run_analysis(images[0],[tool],output_dir=str(folder/'retry'),extra_images=images,module_params=retry)
                result=out['results'].get(tool,{})
                calls+=1
            # Normalize plot paths to browser-served output URLs.
            if result:
                result=copy.deepcopy(result)
                for key,path in result.get('plots',{}).items():
                    if isinstance(path,str):
                        try: result['plots'][key]='/output/'+Path(path).resolve().relative_to((ROOT/'output').resolve()).as_posix()
                        except ValueError: pass
            else:
                result={}
            result['quality']=assess(tool,result)
            t['results'][tool]=result
            quality=result['quality']
            if quality['status'] in ('usable','limited'):
                t['completed'].append(tool); t['errors'].pop(tool,None)
                if quality['status']=='limited':
                    event(t,'check',TOOL_BY_ID[tool]['name_cn']+'已获得测量结果，详细解释见下方报告。')
                else:
                    event(t,'check',TOOL_BY_ID[tool]['name_cn']+'已获得可用指标，继续检查剩余目标。')
            else:
                t['errors'][tool]=str(out['errors'].get(tool) or '；'.join(quality['reasons']) or result.get('message') or '未获得有效测量指标')[:600]
                event(t,'check',TOOL_BY_ID[tool]['name_cn']+'尚未通过结果检查，需要补充材料或调整选区。')
            attempted.add(tool)
        missing=[k for k in t['plan'] if k not in t['completed']]
        if t['status']=='running':
            if missing:
                t.update(status='waiting_input',question='已保留执行记录和已有结果。请补充：'+'；'.join(TOOL_BY_ID[k]['name_cn']+'（'+t['errors'].get(k,'尚未完成')+'）需要'+NEEDS[k] for k in missing)+'。上传材料或调整高级参数后发送“继续”。')
                event(t,'question',t['question'])
            else:
                t.update(status='completed',question='')
                event(t,'complete','本次检测计划已完成。')
        if t['results']:
            if t['use_llm'] and is_llm_available():
                event(t,'report','正在综合分析测量结果并生成报告。')
            else:
                event(t,'report','正在生成本地分析报告。')
            report, method, fallback_reason = generate_report_with_metadata(
                {'results':t['results'],'errors':t['errors']},
                user_prompt=t['goal'],
                use_llm=t['use_llm'],
            )
            t['report_md']=report
            t['report_method']=method
            t['report_fallback_reason']=fallback_reason
            if method=='llm':
                event(t,'report','已结合目标和实际测量指标完成综合分析。')
            elif t['use_llm']:
                event(t,'report','综合分析服务暂不可用，已生成基础报告。')
            else:
                event(t,'report','离线模式已生成本地模板报告。')
            persist(t)
    except Exception as exc:
        t.update(status='failed',question='执行出现问题，已保留任务。请检查材料或参数后重试。')
        event(t,'error',str(exc)[:600])
    finally:
        with LOCK: t['worker']=False; persist(t)

def launch(t):
    t.update(status='running',cancel=False,worker=True,question='')
    threading.Thread(target=worker,args=(t,),daemon=True).start()

@bp.post('/api/tasks')
def create():
    t={'session_id':uuid.uuid4().hex[:12],'goal':request.form.get('prompt','').strip() or '分析当前测试图片支持的像质指标','status':'running','events':[],'plan':[],'completed':[],'results':{},'errors':{},'report_md':'','report_method':'','report_fallback_reason':'','question':'','files':[],'module_params':{},'cancel':False,'worker':False}
    try:
        options(t)
        added=save_uploads(t)
        if added: event(t,'input',f'已接收 {added} 张图片。')
    except Exception as exc: return jsonify(error=str(exc)),400
    with LOCK: TASKS[t['session_id']]=t; launch(t); return jsonify(public(t)),202

@bp.get('/api/tasks/<task_id>')
def get_task(task_id):
    with LOCK:
        t=TASKS.get(task_id)
        return (jsonify(public(t)) if t else (jsonify(error='任务不存在或服务已重启'),404))

@bp.post('/api/tasks/<task_id>/resume')
def resume(task_id):
    with LOCK:
        t=TASKS.get(task_id)
        if not t: return jsonify(error='任务不存在'),404
        if t['worker']: return jsonify(error='任务仍在执行，请稍后再试'),409
        try:
            options(t)
            added=save_uploads(t)
            # Before a plan exists, new material replaces the unclassified or
            # conflicting image; otherwise worker would always reuse files[0].
            if added and not t['plan']:
                t['files'] = t['files'][-added:]
            if added: event(t,'input',f'已补充 {added} 张图片，当前任务共 {len(t["files"])} 张。')
        except Exception as exc: return jsonify(error=str(exc)),400
        message=request.form.get('prompt','').strip()
        if message: event(t,'user',message)
        if not t['plan']:
            if message and message!='继续': t['goal']+='；'+message
        if t['explicit']: t['plan']=list(dict.fromkeys(t['plan']+t['explicit']))
        launch(t); return jsonify(public(t)),202

@bp.post('/api/tasks/<task_id>/cancel')
def cancel(task_id):
    with LOCK:
        t=TASKS.get(task_id)
        if not t: return jsonify(error='任务不存在'),404
        t['cancel']=True
        if not t['worker']: t['status']='cancelled'
        event(t,'stop','已请求停止，将在当前工具调用结束后停止。')
        return jsonify(public(t))
