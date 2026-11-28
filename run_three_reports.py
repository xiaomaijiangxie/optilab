import io, json, sys, time
from pathlib import Path
from server import app

root = Path(__file__).resolve().parents[2]
out = root/'决赛'/'整合版三份报告截图'
out.mkdir(exist_ok=True)
cases = [
    ('01_清晰度','sfr','分析斜边测试图的清晰度和MTF',root/'reference'/'Matlab程序'/'图片'/'sfr180T.bmp'),
    ('02_色彩','color','分析色卡的色彩准确性',root/'reference'/'Matlab程序'/'图片'/'colorD65.bmp'),
    ('03_畸变','distortion','分析网格图的几何畸变',root/'tests'/'assets'/'distortion_DIS180R1.jpg'),
]
client=app.test_client()
manifest=[]
for name,tool,prompt,path in cases:
    response=client.post('/api/tasks',data={'prompt':prompt,'tools':tool,'use_llm':'false','use_vlm':'false','images':(io.BytesIO(path.read_bytes()),path.name)},content_type='multipart/form-data')
    if response.status_code!=202: raise RuntimeError((name,response.status_code,response.get_data(as_text=True)))
    task_id=response.get_json()['session_id']
    start=time.monotonic()
    while True:
        snapshot=client.get('/api/tasks/'+task_id).get_json()
        if snapshot['status']!='running': break
        if time.monotonic()-start>240: raise TimeoutError(name)
        time.sleep(1)
    (out/(name+'.json')).write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/(name+'.md')).write_text(snapshot.get('report_md',''),encoding='utf-8')
    item={'name':name,'task_id':task_id,'status':snapshot['status'],'report_method':snapshot.get('report_method'),'errors':snapshot.get('errors'),'input':str(path)}
    manifest.append(item)
    print(json.dumps(item,ensure_ascii=False),flush=True)
(out/'清单.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
