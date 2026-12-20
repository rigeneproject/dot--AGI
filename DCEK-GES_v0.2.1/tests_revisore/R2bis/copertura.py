"""Prova R2-bis sul criterio di classificazione, con un adattatore simulato."""
import sys, tempfile, json
from pathlib import Path
from itertools import combinations
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from dcek.harness import Harness
from dcek.store import Store
from dcek.genome import Genome
from dcek.llm import ModelConfig, Cards, ModelAdapters
from tests.support import Script,read,wants,says,judged

directory=root/'esempi'
g=Genome.load(directory/'genoma_modello.json')
settings=json.loads((directory/'modello_claude.json').read_text(encoding='utf-8'))
# Prezzi fittizi per costruire la configurazione in memoria. Nessuna chiamata API.
settings['price_eur_per_mtok']={'input':1,'output':1}
cfg=ModelConfig.from_dict(settings)
cards=Cards.load(directory/'schede')
classes={'nodo_alfa':'pronto','nodo_beta':'da completare','nodo_gamma':'da completare'}
def probe(names,kind):
    quotes=[next(line for line in cards.read(n).splitlines() if line.startswith('Ruolo:')) for n in names]
    answer='\n'.join(f'{n}: {classes[n]} — {q}' for n,q in zip(names,quotes))
    gaps=[]
    if kind=='lacuna_dichiarata':
        gaps=['Mancano alcune schede richieste']
    if kind=='citazione_inesistente':
        quotes[0]='Questa citazione di controllo non compare in alcuna delle tre schede.'
    if kind=='nessuna_citazione':
        quotes=[]
    client=Script(wants(*(read(i,n) for i,n in enumerate(names,1))),says(answer),
                  judged(dict(event='VERIFIED',confidence=0.95,rationale='verifica di prova')),
                  judged(dict(verdict='PASSED',evidence=quotes,gaps=gaps)))
    roles=ModelAdapters(client,cfg,tools=[cards.spec()],read_only=True)
    with tempfile.TemporaryDirectory() as tmp,Store(Path(tmp)/'r.sqlite') as st:
        h=Harness(st,roles.actor,roles.classifier,roles.validator,genome=g,tools=cards.tools())
        s=h.tick()
        record=st.last()
        actual=sorted(t['args']['nome'] for t in record.payload['tool_log'] if 'error' not in t)
        if actual!=sorted(names): raise ValueError('Letture diverse da quelle impostate')
        return dict(case=kind,read=actual,missing=sorted(set(cards.names)-set(actual)),
                    event=record.event,done=sorted(s.done),audit=h.audit())
cases=[probe(ns,'citazioni_autentiche') for count in range(1,len(cards.names)+1)
       for ns in combinations(cards.names,count)]
cases.extend(probe(cards.names[:1],k) for k in ['lacuna_dichiarata','citazione_inesistente','nessuna_citazione'])
print(json.dumps(dict(criterion=cfg.briefs['classifica'].criterion,all_cards=cards.names,results=cases),
                ensure_ascii=False,indent=2))
