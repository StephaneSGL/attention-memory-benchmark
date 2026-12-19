"""Independent, locally composed passages, without graded answers or test prompt text."""
from hashlib import sha256
def passages():
    stations=['ébénisterie','reliure','peinture','couture','poterie','cuisine','imprimerie','photographie']
    action=['transféré','trié','préparé','mesuré','rangé','commandé','repéré','reçu']
    names=['Camille','Théo','Lina','Julien','Zélie','Mathilde','Nadir','Luc']
    for j,site in enumerate(stations):
        body=[f"Journal de l'atelier de {site}. Relevés chronologiques pour la passation du soir.\n"]
        for i in range(120):
            a=sha256(f'calibration-moe-{j}-{i}'.encode()).digest()
            body.append(f"À {7+i//10} h {6*(i%10):02}, {names[a[0]%8]} a {action[a[1]%8]} {a[2]+2} pièces. "
                        f"Le bordereau {i+1} concerne la zone {chr(65+a[3]%24)} et le chariot {a[4]+31}.\n")
        yield ''.join(body)

def samples(tok):
    passages_ids=[tok.encode(x,add_special_tokens=False) for x in passages()]
    for rows,n in [(passages_ids[:4],256),(passages_ids[4:],2048)]:
        assert all(len(r)>n+24 for r in rows)
        yield n,[r[:n+24] for r in rows]

def protected(stats):
    assert stats['observations']==192
    return sorted(sorted(range(48),key=lambda i:(-stats['set_flips'][i],-stats['tv'][i],i))[:8])
