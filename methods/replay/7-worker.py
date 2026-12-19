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

    def trial(self,rows,targets,arm,t,bridge):
        from testsets import grade
        rec,cache,first,step=self.begin(rows,arm,15)
        b=len(rows)
        force=torch.tensor([r[-4:] for r in rows],device='cuda')
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        values=[step(force[:,j-1:j],j) for j in range(1,5)]
        torch.cuda.synchronize()
        rec['decode']=time.perf_counter()-start
        rec['finish']=snapshot()
        assert not (torch.cat(values,1)<0).any()
        rec['final']=profile(cache,self.tap,rec['width']+4,48)
        self.restore(cache,4,rec['width'])
        # Identical two-token conditioning across all arms. The first free
        # token must be produced from the evaluated cache.
        prefix=torch.tensor([bridge]*b,device='cuda')
        with GateProbe(self.layers) as probe:
            a=step(prefix[:,0:1],1)
            y=step(prefix[:,1:2],2)
        assert not (a<0).any()
        routes=combine(probe.ref)
        assert routes[0].shape==(48,2*b,8)
        out=[[] for _ in rows]
        for j in range(12):
            if j:y=step(y,2+j)
            items=y.flatten().tolist()
            for row,token in zip(out,items,strict=True):
                assert token>=0
                if not row or row[-1] not in self.ends:row.append(token)
            if all(row[-1] in self.ends for row in out):break
        correct=[]
        for ids,answer in zip(out,targets,strict=True):
            text=self.tk.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            correct.append(int(grade(t,text,ids[-1] in self.ends,answer)))
        rec.update(ids=out,ok=correct)
        self.tap.reset(None,(),None,0)
        return rec,routes

    def run(self):
        from testsets import examples,B
        self.setup()
        for seed in range(3):
            layers=sorted(range(48),key=lambda j:sha(['frozen-protection',seed,j]))
            self.configs['rand'+str(seed)]=set(layers[8:])
        arms=list(self.configs)
        assert len({tuple(sorted(x)) for x in self.configs.values()})==6
        emit('arms',keep={a:sorted(set(range(48))-v) for a,v in self.configs.items()})
        total=0
        for t in ('arc','gsm'):
            prompts,labels,order,bridge=examples(self.tk,t)
            proof=read('testsets.json')[t]
            assert sha(prompts)==proof['ids'] and sha(labels)==proof['labels']
            assert sha(order)==proof['order'] and bridge==proof['bridge']
            emit('data',group=t,proof=proof)
            if total==0:
                for arm in arms[:3]:
                    self.trial(prompts[:B],labels[:B],arm,t,bridge)
                emit('warm')
            for index,a in enumerate(range(0,len(order),B)):
                p=order[a:a+B]
                rows=[prompts[i] for i in p]
                answers=[labels[i] for i in p]
                routes={}
                shift=total%len(arms)
                seq=arms[shift:]+arms[:shift]
                if (total//len(arms))%2:seq.reverse()
                for rank,arm in enumerate(seq):
                    rec,routes[arm]=self.trial(rows,answers,arm,t,bridge)
                    emit('row',group=t,index=index,rank=rank,arm=arm,**rec)
                for arm in arms[1:]:
                    x=routes['native'][0]
                    y=routes[arm][0]
                    shared=(x[...,None]==y[...,None,:]).any(-1).sum(-1)
                    def per(val):
                        return val.reshape(48,2,len(rows)).sum((0,1)).tolist()
                    stats=compare(routes['native'],routes[arm])
                    flips=per(shared<8)
                    assert sum(flips)==sum(stats['set_flips'])
                    emit('routing',group=t,index=index,arm=arm,flips=flips,slots=per(8-shared),
                         top1=per(x[...,0]!=y[...,0]),tv=sum(stats['tv']),layers=stats['set_flips'])
                del routes
                total+=1
            emit('finished',group=t)
        emit('complete',pairs=total)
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
