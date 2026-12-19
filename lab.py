"""Circuit Trace • single-user, localhost Qwen3 laboratory."""
import argparse, json, time, webbrowser, threading, statistics, traceback
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, DynamicCache
import transformers

class Lab:
    def __init__(self,tiny=False,name='Qwen/Qwen3-1.7B'):
        self.tiny=tiny
        self.name='TEST • random tiny Qwen3' if tiny else name
        self.dev='cuda' if torch.cuda.is_available() and not tiny else 'cpu'
        if tiny:
            torch.set_num_threads(2)
            torch.manual_seed(10)
            cfg=Qwen3Config(vocab_size=256,hidden_size=64,num_hidden_layers=6,num_attention_heads=4,num_key_value_heads=2,head_dim=16,intermediate_size=128)
            cfg._attn_implementation='sdpa'
            self.net=Qwen3ForCausalLM(cfg)
        else:
            self.tok=AutoTokenizer.from_pretrained(name)
            dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if self.dev=='cuda' else torch.float32
            self.net=Qwen3ForCausalLM.from_pretrained(name,dtype=dtype,attn_implementation='sdpa').to(self.dev)
        self.net.eval()
        self.m=self.net.model
        c=self.net.config
        self.n,self.h,self.d,self.w=c.num_hidden_layers,c.num_attention_heads,c.head_dim,c.hidden_size
        self.base=['on']*self.n
        self.cache={}
        self.bridges={}
        self.info=dict(name=self.name,n=self.n,h=self.h,device=torch.cuda.get_device_name() if self.dev=='cuda' else 'CPU')
        self.eos=set() if tiny else {self.tok.eos_token_id,self.tok.convert_tokens_to_ids('<|endoftext|>')}
    def encode(self,msg):
        if self.tiny: return list(json.dumps(msg).encode())
        return self.tok.apply_chat_template(msg,tokenize=True,enable_thinking=False,add_generation_prompt=True)
    def decode(self,seq):
        return ''.join(chr(32+i%95) for i in seq) if self.tiny else self.tok.decode(seq,skip_special_tokens=True)
    def tensor(self,ids): return torch.tensor([ids],device=self.dev)
    def sync(self):
        if self.dev=='cuda': torch.cuda.synchronize()
    def step(self,ids,modes,heads,offset=0,kv=None,trace=None,collect=None):
        x=self.m.embed_tokens(ids)
        pos=torch.arange(offset,offset+ids.size(1),device=self.dev)
        rope=self.m.rotary_emb(x,pos[None])
        for i,(l,mode) in enumerate(zip(self.m.layers,modes)):
            x0=x
            if mode in ('on','noMLP'):
                def gain(module,args):
                    y=args[0].unflatten(-1,(self.h,self.d))
                    return ((y*heads[i]).flatten(-2),)
                handle=l.self_attn.o_proj.register_forward_pre_hook(gain) if i in heads else None
                try:
                    a=l.self_attn(hidden_states=l.input_layernorm(x),position_embeddings=rope,
                        attention_mask=None,past_key_values=kv,cache_position=pos)[0]
                finally:
                    if handle: handle.remove()
                x=x+a
            xa=x
            if mode in ('on','noAttn'):
                x=x+l.mlp(l.post_attention_layernorm(x))
            if mode=='bridge':
                u,v=self.bridges[i]
                x=x+(l.input_layernorm(x)@u)@v
            if collect is not None and i in collect:
                collect[i].append((l.input_layernorm(x0)[0].float(),(x-x0)[0].float()))
            if trace is not None:
                trace.append(torch.stack([z[0,-1] for z in (x0,xa,x)]))
        return self.net.lm_head(self.m.norm(x[:,-1])).float()[0]
    def gains(self,values):
        out={}
        for key,v in values.items():
            i,j=map(int,key.split('-'))
            assert 0<=i<self.n and 0<=j<self.h and v in (0,-1,2,0.5)
            if i not in out: out[i]=torch.ones((self.h,1),device=self.dev,dtype=self.net.dtype)
            out[i][j]=v
        return out
    def fit(self,targets,cal,rank):
        data={i:[] for i in targets}
        for s in cal:
            ids=self.encode([dict(role='user',content=s)])
            self.step(self.tensor(ids[:256]),self.base,{},collect=data)
        for i,pairs in data.items():
            x,y=[torch.cat(items) for items in zip(*pairs)]
            # Reduced-rank ridge fit on normalized inputs, targeting whole block updates
            gram=x@x.T
            gram.diagonal().add_(gram.diagonal().mean()*.05+1e-6)
            _,_,vt=torch.linalg.svd(y,full_matrices=False)
            v=vt[:rank]
            u=x.T@torch.linalg.solve(gram,y@v.T)
            self.bridges[i]=(u.to(self.net.dtype),v.to(self.net.dtype))
    def cost(self,modes):
        c=self.net.config
        a=2*self.w*self.d*(self.h+c.num_key_value_heads)
        f=3*self.w*c.intermediate_size
        total=(a+f)*self.n+self.w*c.vocab_size
        saved=sum({'on':0,'off':a+f,'noAttn':a,'noMLP':f,'bridge':a+f-(2*self.w*self.bridges[i][0].shape[1] if i in self.bridges else 0)}[m] for i,m in enumerate(modes))
        return round(100*saved/total,2)
    def lens(self,trace):
        z=torch.stack(trace).float()
        norms=z.norm(dim=-1)
        rel=(z[:,1:]-z[:,:-1]).norm(dim=-1)/norms[:,0,None].clamp_min(1e-8)
        logits=self.net.lm_head(self.m.norm(z[:,2].to(self.net.dtype))).float()
        p,t=logits.softmax(-1).max(-1)
        return [[self.decode([k]) or f'#{k}',round(q,5),round(a,4),round(b,4)] for k,q,(a,b) in zip(t.tolist(),p.tolist(),rel.tolist())]
    def generate(self,ids,modes,heads,limit):
        kv=DynamicCache(config=self.net.config)
        x=self.tensor(ids)
        out=[]
        tr=[]
        for j in range(limit):
            y=self.step(x,modes,heads,0 if j==0 else len(ids)+j-1,kv,tr if j==0 else None)
            if j==0: first=y
            k=int(y.argmax())
            if k in self.eos: break
            out.append(k)
            x=self.tensor([k])
        return dict(text=self.decode(out),tokens=out,trace=self.lens(tr)),first
    def bench(self,ids,modes,heads):
        seq=self.tensor(ids)
        def run():
            kv=DynamicCache(config=self.net.config)
            self.step(seq,modes,heads,0,kv)
            for k in range(8): self.step(seq[:,-1:],modes,heads,len(ids)+k,kv)
        run()
        times=[]
        for _ in range(3):
            self.sync()
            start=time.perf_counter()
            run()
            self.sync()
            times.append((time.perf_counter()-start)*1000)
        return round(statistics.median(times),2)
    @torch.inference_mode()
    def request(self,b):
        ids=self.encode(b['messages'])
        if len(ids)>2048: raise ValueError('Over 2048 input tokens. Start a new chat or shorten the prompt.')
        modes=b['modes']
        assert len(modes)==self.n and all(x in ('on','off','noAttn','noMLP','bridge') for x in modes)
        heads=self.gains(b['heads'])
        limit=max(1,min(192,int(b['limit'])))
        targets=[i for i,m in enumerate(modes) if m=='bridge']
        if targets:
            cal=[s.strip() for s in b['cal'].splitlines() if s.strip()][:8]
            if not cal: raise ValueError('Add independent calibration examples.')
            rank=int(b['rank'])
            assert rank in (4,16,32,64)
            key=(tuple(cal),rank)
            if self.cache.get('fit')!=key:
                self.bridges.clear()
                self.cache['fit']=key
            new=set(targets)-self.bridges.keys()
            if new: self.fit(new,cal,rank)
        k=(tuple(ids),limit)
        if self.cache.get('prompt')!=k:
            self.cache['ref']=self.generate(ids,self.base,{},limit)
            self.cache['prompt']=k
        ref,p=self.cache['ref']
        def trial(ms):
            test,q=self.generate(ids,ms,heads,limit)
            if not torch.isfinite(q).all(): raise ValueError('Non-finite logits. Reduce gains or restore blocks.')
            a,c=ref['tokens'],test['tokens']
            prefix=next((i for i,(x,y) in enumerate(zip(a,c)) if x!=y),min(len(a),len(c)))
            return dict(test=test,saved=self.cost(ms),prefix=prefix,exact=a==c,
                kl=round(max(0,float((p.softmax(0)*(p.log_softmax(0)-q.log_softmax(0))).sum())),6))
        result=trial(modes)
        if b.get('bench'):
            result['ms']=[self.bench(ids,self.base,{}),self.bench(ids,modes,heads)]
        if targets:
            result['bypass']=trial(['off' if x=='bridge' else x for x in modes])
        return dict(ref=ref,inputs=len(ids),**result)

class Handler(BaseHTTPRequestHandler):
    def send(self,data,code=200):
        html=isinstance(data,bytes)
        if not html: data=json.dumps(data,allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type','text/html; charset=utf-8' if html else 'application/json')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path=='/': self.send(Path(__file__).with_name('index.html').read_bytes())
        elif self.path=='/info': self.send(lab.info)
        else: self.send_error(404)
    def do_POST(self):
        if self.path!='/run' or self.headers.get('Content-Type')!='application/json' or self.headers.get('Host')!=host or self.headers.get('Origin') not in (None,'http://'+host):
            return self.send_error(403)
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<200000: raise ValueError('Request too large')
            self.send(lab.request(json.loads(self.rfile.read(n))))
        except Exception as e:
            traceback.print_exc()
            self.send(dict(error=str(e) or 'Invalid configuration'),400)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--tiny',action='store_true')
    args.add_argument('--model',default='Qwen/Qwen3-1.7B')
    args.add_argument('--port',type=int,default=8047)
    args.add_argument('--no-browser',action='store_true')
    a=args.parse_args()
    if transformers.__version__!='4.57.3': raise RuntimeError('Use the supplied launcher or install transformers==4.57.3')
    lab=Lab(a.tiny,a.model)
    host='127.0.0.1:'+str(a.port)
    server=HTTPServer(('127.0.0.1',a.port),Handler)
    print(lab.info,'http://'+host,flush=True)
    if not a.no_browser: webbrowser.open('http://'+host)
    server.serve_forever()
