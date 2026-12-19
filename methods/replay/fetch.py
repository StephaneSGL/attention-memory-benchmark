from pathlib import Path
import hashlib,urllib.request,json
root=Path(__file__).parent
sets={'gsm':('openai/gsm8k','740312add88f781978c0658806c59bc2815b9866','main/test-00000-of-00001.parquet'),'arc':('allenai/ai2_arc','210d026faf9955653af8916fad021475a3f00453','ARC-Challenge/test-00000-of-00001.parquet')}
def fetch(tag):
    name,rev,filename=sets[tag]
    file=root/(tag+'.parquet')
    if not file.exists():
        url=f'https://huggingface.co/datasets/{name}/resolve/{rev}/{filename}'
        with urllib.request.urlopen(url,timeout=60) as f:raw=f.read()
        assert raw[:4]==b'PAR1'
        file.write_bytes(raw)
    return file,hashlib.sha256(file.read_bytes()).hexdigest()
if __name__=='__main__':
    for t in sets:print(t,fetch(t))
