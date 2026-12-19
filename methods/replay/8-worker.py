"""One child per checkpoint. This file only runs on the approved GPU."""
from pathlib import Path
import gc,inspect,json,math,os,sys,time,hashlib
import torch
import transformers
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from questions import CASES,inputs
from cache8 import Tap,profile,GateProbe,combine,compare,Prefix
from calibration import samples,protected
import parity

BASE=Path(__file__).resolve().parent
def read(name):
    return json.loads((BASE/name).read_text())


def emit(event,**kw):
    print("PKV "+json.dumps(dict(event=event,tag=TAG,ts=round(time.time(),3),**kw),
                           separators=(',',':'),ensure_ascii=True,allow_nan=False),flush=True)


def gpu():
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Requires one GPU")
    g=torch.cuda.get_device_properties(0)
    if not ('RTX PRO 6000 BLACKWELL' in g.name.upper() and g.total_memory>=90*2**30
            and (g.major,g.minor)==(12,0)):
        raise RuntimeError(str(g))
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    return dict(name=g.name,vram=g.total_memory,free=torch.cuda.mem_get_info()[0],
                cuda=torch.version.cuda,torch=str(torch.__version__),transformers=transformers.__version__)


def load(folder):
    t0=time.monotonic()
    tk=AutoTokenizer.from_pretrained(folder,local_files_only=True,
                     **({'fix_mistral_regex':True} if TAG=='m24' else {}))
    frozen=read('prompts.json')[TAG]
    rows=frozen['ids']
    assert hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()==frozen['sha']
    try:
        verify=inputs(tk,TAG)[1]
    except Exception as e:
        verify='template-'+type(e).__name__
    for ids,(_,q,_) in zip(rows,CASES,strict=True):
        assert q.split('\n')[0][:12] in tk.decode(ids,skip_special_tokens=False), 'prompt check'
    emit('tokenizer',frozen=frozen['sha'],reencoded=verify,eos=tk.eos_token_id,lens=list(map(len,rows)))
    assert TAG=='q30'
    opt=dict(local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    m=AutoModelForCausalLM.from_pretrained(folder,**opt)
    layout={'format':'BF16','weight_bytes':sum(p.nbytes for p in m.parameters())}
    assert next(m.parameters()).dtype==torch.bfloat16
    assert (m.config.num_experts,m.config.num_experts_per_tok,m.config.num_key_value_heads)==(128,8,4)
    assert all(p.is_cuda for p in m.parameters()) and m.config._attn_implementation=='sdpa'
    m.eval()
    depth=m.config.num_hidden_layers
    assert depth==dict(q32=64,m24=40,l70=80,q30=48)[TAG]
    assert m.config.head_dim==128 and getattr(m.config,'sliding_window',None) is None
    torch.cuda.synchronize()
    emit('loaded',depth=depth,layout=layout,secs=time.monotonic()-t0,
         allocated=torch.cuda.memory_allocated(),peak=torch.cuda.max_memory_allocated(),
         kv=m.config.num_key_value_heads,heads=m.config.num_attention_heads,
         experts=str(getattr(m.config,'_experts_implementation',None)))
    return m,tk,rows


from transformers import DynamicCache
from longcases import cases
from expand import expand

def snapshot():
    return dict(allocated=torch.cuda.memory_allocated(),peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.memory_reserved())

def sha(rows):
    return hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()

class Bench:
    def __init__(self,m,tk,rows,packer,reader):
        self.m,self.tk,self.rows=m,tk,rows
        self.n=m.config.num_hidden_layers
        self.tap=Tap(ALL_ATTENTION_FUNCTIONS['sdpa'],packer,reader)
        self.layers=m.model.layers
        ALL_ATTENTION_FUNCTIONS.register('sdpa',self.tap)
        self.cache_name='cache' if 'cache' in inspect.signature(m.forward).parameters else 'past_key_values'
        eos=m.generation_config.eos_token_id
        self.ends=set(eos if isinstance(eos,list) else [eos])|{tk.eos_token_id}
        self.pad=tk.pad_token_id if tk.pad_token_id is not None else tk.eos_token_id

    def forward(self,x,mask,pos,cache):
        out=self.m(input_ids=x,attention_mask=mask,position_ids=pos,
                   use_cache=True,logits_to_keep=1,**{self.cache_name:cache})
        store=getattr(out,'cache',None)
        if store is None:store=out.past_key_values
        assert store is cache
        logits=out.logits[:,-1].float()
        if x.shape[1]>1:self.first_logits=logits
        ids=logits.argmax(-1,keepdim=True)
        return ids.masked_fill(~logits.isfinite().all(1,keepdim=True),-1)


    def setup(self):
        full=set(range(48))
        self.configs={'native':set(),'guided':full-{1,3,5,7,16,18,29,30},'fixed':full-set(range(3,48,6))}
        assert all(len(v)==40 for k,v in self.configs.items() if k!='native')

    def begin(self,rows,arm,extra):
        lengths=list(map(len,rows))
        width=max(lengths)
        assert width+extra<=self.m.config.max_position_embeddings
        b=len(rows)
        x=torch.tensor([[self.pad]*(width-n)+row for row,n in zip(rows,lengths)],device='cuda')
        pads=torch.tensor([width-n for n in lengths],device=x.device,dtype=torch.int32)
        ispad=width!=min(lengths)
        mask=(torch.arange(width,device=x.device)[None,:]>=pads[:,None]).long() if ispad else None
        pos=(mask.cumsum(1)-1).clamp_min(0) if ispad else torch.arange(width,device=x.device)[None,:].expand(b,-1)
        cache=DynamicCache(config=self.m.config)
        self.tap.reset(cache,self.configs[arm],pads,width)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=snapshot()
        stamp=time.perf_counter()
        first=self.forward(x,mask,pos,cache)
        torch.cuda.synchronize()
        pre=time.perf_counter()-stamp
        post=snapshot()
        first_hash=hashlib.sha256(self.first_logits.cpu().numpy().tobytes()).hexdigest()
        self.first_logits=None
        stats=profile(cache,self.tap,width,self.n)
        assert self.tap.count==dict.fromkeys(range(48),1)
        assert not (first<0).any()
        measure=dict(pre=pre,start=start,post=post,storage=stats,logits=first_hash,width=width,b=b)
        fullmask=None if mask is None else torch.nn.functional.pad(mask,(0,extra),value=1)
        last_pos=pos[:,-1:]
        def step(y,j):
            return self.forward(y,None if fullmask is None else fullmask[:,:width+j],last_pos+j,cache)
        return measure,cache,first,step
    def restore(self,cache,steps,width):
        for layer in cache.layers:
            n=0 if isinstance(layer,Prefix) else width
            assert layer.keys.shape[2]==n+steps
            layer.keys=layer.keys[:,:,:n,:]
            layer.values=layer.values[:,:,:n,:]
            assert layer.get_seq_length()==width
        self.tap.count.update(dict.fromkeys(range(self.n),-steps))
        assert self.tap.count==dict.fromkeys(range(self.n),1)

    def trial(self,ex,arm,index,warm=False):
        from contexts import grade
        n=len(ex['ids'])
        extend=ex['answer'] is None
        extra=4096 if extend else 31
        rec,cache,first,step=self.begin([ex['ids']],arm,extra)
        y=first
        if not extend:
            # One matched continuation from the same suffix, then restore for free answers.
            force=torch.tensor([ex['ids'][-31:]],device='cuda')
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            timer=time.perf_counter()
            values=[step(force[:,j-1:j],j) for j in range(1,32)]
            torch.cuda.synchronize()
            rec['decode']=time.perf_counter()-timer
            rec['finish']=snapshot()
            rec['final']=profile(cache,self.tap,n+31,48)
            assert not (torch.cat(values,1)<0).any()
            self.restore(cache,31,n)
            ids=[]
            for j in range(12):
                if j:y=step(y,j)
                yid=int(y.item())
                assert yid>=0
                ids.append(yid)
                if yid in self.ends:break
            text=self.tk.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            stop=ids[-1] in self.ends
            rec.update(ids=ids,text=text,stop=stop,correct=stop and text.strip()==str(ex['answer']))
            if not warm:emit('test',index=index,arm=arm,**rec)
        else:
            emit('start_long',arm=arm,**rec)
            forced=torch.tensor([ex['ids'][-4096:]],device='cuda')
            free=[];stopped=False;elapsed=0.
            for j in range(1,4097):
                if j==1 or (j-1)%256==0:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    timer=time.perf_counter()
                if not stopped:
                    token=int(y.item())
                    assert token>=0
                    free.append(token)
                    if token in self.ends:stopped=True
                    cur=y
                else:
                    cur=forced[:,j-1:j]
                y=step(cur,j)
                if j%256==0:
                    torch.cuda.synchronize()
                    elapsed+=time.perf_counter()-timer
                    info=snapshot()
                    assert int(y.item())>=0
                    data=profile(cache,self.tap,n+j,48)
                    assert self.tap.count==dict.fromkeys(range(48),j+1)
                    text=self.tk.decode(free,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    emit('checkpoint',arm=arm,appends=j,free=len(free),stopped=stopped,wall=elapsed,
                         mem=info,storage=data,quality=grade(text),sha=sha(free))
            for i in range(0,len(free),256):
                emit('generated',arm=arm,offset=i,ids=free[i:i+256])
        self.tap.reset(None,(),None,0)
    def run(self):
        import contexts,itertools
        self.setup()
        def tiled(fn):
            def run(x):
                if x.shape[1]<=16384:return fn(x)
                return torch.cat([fn(u) for u in x.split(16384,dim=1)],1)
            return run
        for layer in self.layers:layer.mlp.forward=tiled(layer.mlp.forward)
        tasks=contexts.build(self.tk)
        assert len(tasks)==9 and all(len(r['ids'])==131072 for r in tasks)
        checks=[sha(ex['ids']) for ex in tasks]
        assert checks==read('context-hashes.json')
        emit('context',hashes=checks,limit=self.m.config.max_position_embeddings,mlp_step=16384)
        for arm in self.configs:
            self.trial(dict(ids=tasks[0]['ids'][:8192],answer=0),arm,-1,True)
        emit('warm')
        for index in (0,3,4,7,1,2,5,6,8):
            order=list(itertools.permutations(self.configs))[index%6]
            for arm in order:
                gc.collect()
                torch.cuda.empty_cache()
                emit('begin',index=index,arm=arm)
                self.trial(tasks[index],arm,index)
        emit('complete')
if __name__=='__main__':
    TAG=sys.argv[1]
    card=gpu()
    folder=Path(sys.argv[2])
    emit('gpu',**card)
    if card['free'] < (sum(read('manifest.json')[TAG]['weights'].values())+16*2**30):
        raise RuntimeError('Insufficient memory for the safety margin')
    torch.manual_seed(431)
    torch.set_num_threads(4)
    with torch.inference_mode():
        packer,reader,checks=parity.select()
        emit('parity',**checks)
        assert checks['reader']=='int8read.decode' and checks['packer']=='int8pack.pack'
    torch.cuda.empty_cache()
    model,tok,rows=load(folder)
    with torch.inference_mode():
        Bench(model,tok,rows,packer,reader).run()
