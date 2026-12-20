"""Eseguire con Python 3.12 passando la directory originale della v0.2 estratta."""
import sys, tempfile, json
from pathlib import Path
root = Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from dcek.adapters import Scripted,SimulatedCrash
from dcek.harness import Harness
from dcek.store import Store
from dcek.gating import resolve
from dcek.genome import default_genome
from dcek.contracts import Classification,Validation
from dcek.llm import ModelAdapters, notes_from, CLASSES
from tests.test_llm import CONFIG,CARDS
from tests.support import Script,read,wants,says,judged

G=default_genome()
base=dict(event='VERIFIED',verdict='PASSED',evidence=['scheda A'])
results={}
def save(key,**kw):
    results[key]=kw

def scripted(store,steps,g=G):
    a=Scripted(steps)
    return Harness(store,a.actor,a.classifier,a.validator,genome=g,tools=a.tools())

# Stesse API dell'adattatore, con risposte locali prefissate e senza credenziali.
def simulated(confidence,gaps):
    seq=[wants(read(1,'alfa')), says('Ho classificato Alfa.'),
         judged(dict(event='VERIFIED',confidence=confidence,rationale='completato')),
         judged(dict(verdict='PASSED',evidence=['Ruolo: archivio dei verbali di riunione.'],gaps=gaps))]
    return ModelAdapters(Script(*(seq*2)),CONFIG,tools=[CARDS.spec()],read_only=True)

with tempfile.TemporaryDirectory() as tmp:
    def db(k):
        return Store(Path(tmp)/(k+'.sqlite'))
    for name,conf,gaps in [('lacuna',0.9,['Manca la classificazione obbligatoria di Beta.']),
                            ('confidenza',1.2,[])]:
        with db(name) as st:
            a=simulated(conf,gaps)
            h=Harness(st,a.actor,a.classifier,a.validator,genome=G,tools=CARDS.tools())
            s=h.run(max_actions=2)
            save(name,status=s.status,first_event=st.records()[2].event,
                 first_validation=st.records()[2].payload.get('validation'),audit=h.audit())
    save('evidenza_bianca',event=resolve(G,Classification('VERIFIED'),Validation('PASSED',('  ',))))
    with db('budget') as st:
        h=scripted(st,[dict(base,tokens=1000),dict(base,tokens=20000)])
        s=h.run()
        save('budget',limit=G.budget.tokens,used=h.spent().tokens,status=s.status,audit=h.audit())
    with db('interruzione') as st:
        h=scripted(st,[dict(base,crash=True),base])
        try:
            h.tick()
        except SimulatedCrash:
            pass
        h.operator('PAUSE')
        h.operator('RESUME')
        s=h.tick()
        save('interruzione',status=s.status,records=[[r.kind,r.event,r.payload.get('attempt')] for r in st.records()],audit=h.audit())
    with db('pausa') as st:
        h=scripted(st,[dict(base,observation='Risposta arrivata durante la pausa')])
        old=h.actor.act
        def during(goal,ctx):
            h.operator('PAUSE')
            return old(goal,ctx)
        h.actor.act=during
        s=h.tick()
        h.operator('RESUME')
        save('pausa',state_at_receipt=s.status,ticks=s.ticks,late=st.records()[-2].payload.get('late'),notes=notes_from(st.records()))
    for path in sorted((root/'esempi').glob('scenario*.json')):
        with db(path.stem) as st:
            a=Scripted.from_file(path)
            h=Harness(st,a.actor,a.classifier,a.validator,genome=G,tools=a.tools())
            s=h.run()
            save(path.name,status=s.status,steps=s.ticks,audit=h.audit())
save('classi',absent=sorted({'DENIED','STOP','PAUSE'}-set(CLASSES)))
print(json.dumps(results,indent=2,ensure_ascii=False))
