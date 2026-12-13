"""Wan2.2 TI2V 5B for an existing ComfyUI installation. Python 3.10+."""
import hashlib,json,os,queue,shutil,subprocess,threading,urllib.request,webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

MODELS=[["Wan_2.2_ComfyUI_Repackaged","diffusion_models","wan2.2_ti2v_5B_fp16.safetensors"],["Wan_2.1_ComfyUI_repackaged","text_encoders","umt5_xxl_fp8_e4m3fn_scaled.safetensors"],["Wan_2.2_ComfyUI_Repackaged","vae","wan2.2_vae.safetensors"]]
TEMPLATE='https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/video_wan2_2_5B_ti2v.json'
events=queue.Queue()
stop=threading.Event()
def check():
    if stop.is_set(): raise RuntimeError('Pausiert. Zum Fortsetzen erneut starten.')
def fetch(link,headers=None):
    return urllib.request.urlopen(urllib.request.Request(link,headers=headers or {}),timeout=60)
def info(repo,folder,name):
    path='split_files/'+folder+'/'+name
    with fetch('https://huggingface.co/api/models/Comfy-Org/'+repo+'?blobs=true') as r:meta=json.load(r)
    file=next((x for x in meta['siblings'] if x['rfilename']==path),None)
    if not file or not file.get('lfs',{}).get('sha256'):raise RuntimeError('Keine Prüfsumme für '+name)
    return ('https://huggingface.co/Comfy-Org/'+repo+'/resolve/'+meta['sha']+'/'+path,file['lfs']['size'],file['lfs']['sha256'])
def verify(f,sha):
    h=hashlib.sha256()
    with f.open('rb') as r:
        for chunk in iter(lambda:r.read(4*1024**2),b''):
            check();h.update(chunk)
    return h.hexdigest()==sha
def transfer(f,link,size,sha):
    check()
    f.parent.mkdir(exist_ok=True,parents=True)
    part=f.with_name(f.name+'.wanpart')
    if f.exists():
        events.put(('msg','Prüfe vorhandene Datei '+f.name))
        if f.stat().st_size==size and verify(f,sha):return
        raise RuntimeError('Vorhandene Datei weicht ab. Sie bleibt unverändert. Bitte prüfen: '+str(f))
    start=part.stat().st_size if part.exists() else 0
    if start>size:raise RuntimeError('Teildatei zu groß: '+str(part))
    if start<size:
        with fetch(link,{'Range':f'bytes={start}-'} if start else {}) as r:
            if r.status==200:start=0
            elif r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-'):raise RuntimeError('Downloadposition ungültig.')
            with part.open('ab' if start else 'wb') as w:
                while True:
                    check()
                    chunk=r.read(4*1024**2)
                    if not chunk:break
                    w.write(chunk)
                    events.put(('progress',(f.name,w.tell()/size)))
    if part.stat().st_size!=size:raise RuntimeError('Download unvollständig. Bitte erneut starten.')
    events.put(('msg','Prüfe SHA-256 · '+f.name))
    if not verify(part,sha):
        raise RuntimeError('Prüfsumme falsch. Entferne nur diese Teildatei und starte erneut: '+str(part))
    part.rename(f)
def workflow(data):
    nodes={n['type']:n for n in data['nodes']}
    nodes['Wan22ImageToVideoLatent']['widgets_values']=[640,352,33,1]
    nodes['KSampler']['widgets_values'][2]=12
    nodes['CreateVideo']['widgets_values'][0]=16
    nodes['SaveVideo']['widgets_values'][0]='video/Wan-Test'
    nodes['LoadImage']['mode']=4
    for node in data['nodes']:
        if node['type']=='CLIPTextEncode' and node['widgets_values'][0].startswith('Low contrast'):
            node['widgets_values'][0]='A yellow excavator slowly lifts a bucket of sand on a construction site in morning sunlight, sand trickles down, steady wide shot, realistic motion.'
    return data
def setup(root):
    try:
        events.put(('msg','Prüfe Modellgrößen und Prüfsummen …'))
        files=[]
        for repo,folder,name in MODELS:
            check()
            files.append((root/'models'/folder/name,*info(repo,folder,name)))
        needed=sum(max(0,size-(f.with_name(f.name+'.wanpart').stat().st_size if f.with_name(f.name+'.wanpart').exists() else 0)) for f,link,size,sha in files if not f.exists())
        if shutil.disk_usage(root).free<needed+1024**3:raise RuntimeError(f'Bitte mindestens {needed/1e9+1.1:.1f} GB freimachen oder anderen ComfyUI-Ordner wählen.')
        with fetch(TEMPLATE) as r:data=workflow(json.load(r))
        for args in files:transfer(*args)
        check()
        folder=root/'user/default/workflows'
        folder.mkdir(parents=True,exist_ok=True)
        for i in range(1000):
            file=folder/('Wan-5B-Test'+(f'-{i}' if i else '')+'.json')
            if not file.exists():break
        with file.open('x',encoding='utf8') as w:json.dump(data,w,ensure_ascii=False,indent=2)
        events.put(('done',str(file)))
    except Exception as e:events.put(('error',str(e) or type(e).__name__))
def detect():
    home=Path.home()
    candidates=[home/'Documents/ComfyUI',home/'OneDrive/Documents/ComfyUI',home/'Desktop/ComfyUI_windows_portable/ComfyUI',home/'Downloads/ComfyUI_windows_portable/ComfyUI',Path('C:/ComfyUI'),Path('C:/ComfyUI_windows_portable/ComfyUI')]
    try:
        conf=json.loads((Path(os.environ['APPDATA'])/'ComfyUI/config.json').read_text(encoding='utf8'))
        candidates.insert(0,Path(conf['basePath']))
    except Exception:pass
    return next((str(c) for c in candidates if (c/'models').is_dir()),'')
def main():
    w=tk.Tk();w.title('Wan2.2   /   ComfyUI');w.geometry('630x435')
    w.configure(bg='#101e2b')
    def label(t,size=11):
        l=tk.Label(w,text=t,bg='#101e2b',fg='#ccf5ef',wraplength=570,font=('Segoe UI',size));l.pack(pady=5);return l
    label('WAN 2.2    /    TI2V 5B',18)
    gpu='GPU nicht automatisch erkannt. Ziel: etwa 8 GB VRAM.'
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],creationflags=subprocess.CREATE_NO_WINDOW,timeout=4,text=True).strip()
    except Exception:pass
    label(gpu)
    label('ComfyUI-Ordner auswählen, in dem der Unterordner models liegt.')
    path=tk.StringVar(value=detect())
    ttk.Entry(w,textvariable=path,width=72).pack(padx=15,pady=4)
    def browse():
        p=filedialog.askdirectory()
        if p:path.set(p)
    row=tk.Frame(w,bg='#101e2b');row.pack(pady=5)
    ttk.Button(row,text='Ordner wählen',command=browse).pack(side='left')
    ttk.Button(row,text='ComfyUI herunterladen',command=lambda:webbrowser.open('https://www.comfy.org/download')).pack(side='left')
    label('3 Modelldateien von Comfy-Org · rund 18 GB bei Neuinstallation')
    bar=ttk.Progressbar(w,length=510);bar.pack(pady=6)
    status=label('Bereit · 640 × 352 · 33 Bilder · 16 fps')
    def start():
        root=Path(path.get().strip().strip('"'))
        if root.name.lower()=='models':root=root.parent
        if (root/'ComfyUI/models').is_dir():root=root/'ComfyUI'
        if not path.get().strip() or not (root/'models').is_dir():
            messagebox.showwarning('Ordner','Bitte den vorhandenen ComfyUI-Ordner mit models wählen.');return
        go.config(state='disabled');stop.clear()
        threading.Thread(target=setup,args=(root,),daemon=True).start()
    go=ttk.Button(w,text='Wan2.2 installieren',command=start);go.pack(pady=4)
    ttk.Button(w,text='Pausieren',command=stop.set).pack()
    def tick():
        while not events.empty():
            k,v=events.get()
            if k=='progress':
                name,pct=v;bar['value']=pct*100;status.config(text=f'{name} · {pct:.1%}')
            elif k=='msg':status.config(text=v)
            else:
                go.config(state='normal')
                if k=='done':
                    status.config(text='Fertig · ComfyUI neu starten');bar['value']=100
                    messagebox.showinfo('Fertig','ComfyUI neu starten und diese JSON-Datei ins Fenster ziehen. Dann auf Run klicken.\n'+v)
                    os.startfile(str(Path(v).parent))
                else:status.config(text='Angehalten');messagebox.showwarning('Wan2.2',v)
        w.after(150,tick)
    tick();w.mainloop()
if __name__=='__main__':main()
