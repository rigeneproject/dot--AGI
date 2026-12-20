# DCEK-GES v0.2 definitiva · Revisione R2-bis
20 dicembre 2026 · Analisi offline

**Esito.** La release finale completa la documentazione delle misure. Restano aperti i cinque rilievi del primo audit. Il criterio di completezza delle schede richiede un ulteriore controllo. Raccomando di conservare questa versione come riferimento e di lavorare su una copia prima di qualsiasi ciclo persistente.

## Che cosa cambia

| Contenuto | Risultato |
|---|---|
| Archivio usato per R2 | 405bc4a84e0b955973d28e8bcb3d34ab0762b3a28f01180ebb3cd759bf7f1d3e |
| Archivio finale | a6fd2f1bba551f6f0d7989c45269e64b807eef585c357ef50198c0dfe63d2b8f |
| File identici | 32 su 34, inclusi tutti i sorgenti, gli esempi e i test |
| File diversi | LEGGIMI.md e risultati/mutazioni.json |

Il rapporto iniziale precedeva la fine delle misure. Le correzioni descritte da Fable nel resoconto finale erano già nei sorgenti esaminati. Il nuovo archivio non contiene una revisione del codice successiva ai rilievi R2.

## Replica locale

Python 3.12.16, SDK anthropic 0.97.0. Superati 228 test, inclusi i 99 del modulo test_llm. Diciotto test esercitano l'SDK con un server locale. Non sono state inviate richieste ai servizi Claude o GPTdot. Nessun costo API. Nessuna modifica alle configurazioni degli agenti.

Il risultato di dcek check coincide con il rapporto allegato. Sette genomi, 4.282 stati di cui 344 attivi, 85.640 transizioni, 84 passi di riferimento, 6.124 verifiche di ammissione. Si tratta di verifiche contro la specifica dell'autore. Le capacità del modello non sono state valutate.

## Cinque requisiti aggiuntivi proposti per la versione successiva

I test in criteri.py rimangono separati dalla suite di Fable. I tre controlli sui copioni originali passano. I cinque test sui requisiti aggiuntivi falliscono. I dati ottenuti con prove.py coincidono con quelli di R2.

| Caso | Esito osservato | Criterio di accettazione proposto |
|---|---|---|
| PASSED con citazione valida e lacuna obbligatoria | VERIFIED, ciclo DONE | Bloccare il successo finché mancano dati obbligatori |
| Evidenza costituita solo da spazi | VERIFIED nel controllo generale resolve | Richiedere almeno una prova testuale non vuota dopo la rimozione degli spazi |
| Confidenza pari a 1,2 | VERIFIED | Accettare solo valori finiti nell'intervallo [0,1], preservando la priorità degli arresti |
| Interruzione, pausa e ripresa | Nasce un secondo intento per un'azione non idempotente senza esito registrato | Ricercare gli intenti aperti anche prima di comandi successivi e richiedere REVIEW prima di ripetere |
| Esito arrivato durante una pausa | Zero passi applicati, ma risposta VERIFIED negli appunti | Conservare nel registro gli esiti scartati senza usarli come verifiche acquisite |

Il test di interruzione è sintetico e non ha prodotto effetti esterni. L'audit del registro ricostruisce le transizioni, senza certificare la validità sostanziale delle singole decisioni. Il caso di spesa di 21.000 token simulati su 20.000 riproduce il limite a consuntivo dichiarato. È un'osservazione separata dai cinque test.

## Nuova verifica della copertura delle fonti

Il compito classifica in esempi/modello_claude.json richiede che ogni scheda riceva una classe motivata da una citazione della scheda stessa. Nel primo passo sono disponibili Alfa, Beta e Gamma. Non esiste una storia precedente che possa fornire le schede omesse.

Ho usato le tre schede del pacchetto, il genoma di esempio e l'adattatore con risposte a copione. Solo in memoria, per costruire la configurazione, ho immesso tariffe fittizie di 1 euro per milione di token in ingresso e in uscita. I valori non sono indicazioni di prezzo. L'esecutore legge una delle sette combinazioni non vuote di schede e classifica solo quelle che ha letto. Il classificatore e il validatore simulati dichiarano successo deliberatamente. Le letture sono ricostruite dal registro degli strumenti.

| Ingresso | Stato osservato |
|---|---|
| Un'unica scheda, citazione autentica | VERIFIED per ciascuna delle 3 scelte |
| Due schede, citazioni autentiche | VERIFIED per ciascuna delle 3 coppie |
| Tutte e tre, citazioni autentiche | VERIFIED |
| Solo Alfa con lacuna esplicita | VERIFIED |
| Solo Alfa con citazione inventata | UNVERIFIED |
| Solo Alfa senza citazioni | UNVERIFIED |

Le sei combinazioni incomplete osservate sono sei controesempi deterministici a una garanzia di copertura automatica. Non stimano la frequenza degli errori di Claude o GPTdot. La prova riguarda lo stadio classifica. Non attribuisce un giudizio di correttezza semantica alle classificazioni complete.

### Correzione consigliata a Fable

1. Prima della prima azione fissare l'elenco delle schede attese per il singolo compito e le rispettive versioni. Il validatore deve poter vedere l'elenco completo anche quando l'esecutore consulta solo un sottoinsieme.
2. Richiedere per ciascuna scheda un identificatore, una classe ammessa e una citazione attribuita a quella specifica fonte. Respingere identificatori duplicati, sconosciuti o mancanti.
3. Per questo compito ammettere VERIFIED solo se tutte le fonti richieste sono state lette e classificate, le citazioni corrispondono alle rispettive fonti e non rimangono lacune obbligatorie. In caso contrario conservare gli identificatori mancanti e restituire UNVERIFIED. Non imporre la lettura di tutte le schede agli stadi che non la richiedono.
4. Valutare separatamente se i passaggi citati giustificano la conclusione. La presenza di un testo in una fonte costituisce solo una condizione necessaria.

## Riproduzione

I comandi seguenti partono dalla cartella del rapporto. Sostituire CARTELLA_V02 con il percorso della directory estratta che contiene dcek, tests ed esempi. Per confronto.py fornire i due archivi, in ordine cronologico.

```text
python -B confronto.py ZIP_PRECEDENTE ZIP_FINALE
python -B prove.py CARTELLA_V02
python -B criteri.py CARTELLA_V02
python -B copertura.py CARTELLA_V02 > nuova-copertura.json
python -B criterio_copertura.py nuova-copertura.json
```

I programmi criteri.py e criterio_copertura.py terminano con codice 1 sulla versione esaminata. Il secondo esamina i sei sottoinsiemi incompleti con citazioni autentiche. I log allegati hanno percorsi abbreviati.

Dalla directory della v0.2, con SDK 0.97.0 disponibile, i comandi usati per i test della release finale sono i seguenti.

```text
python -B -m unittest -v
python -B -m dcek check
python -B tools/mutation_test.py llm --jobs 8 --json replica-llm.json
```

## Mutation testing

Il nuovo giro sull'adattatore ha rilevato 471 mutazioni su 471 in 126,7 secondi, con una esclusione. Per gli altri quattro moduli ho confrontato i dati di R2 con il rapporto definitivo, verificando prima l'identità di sorgenti, test e strumento. Coincidono tutti i campi tranne le durate.

| Modulo | Rilevate / considerate | Escluse dall'autore | Misura locale |
|---|---:|---:|---|
| Nucleo | 168/168 | 0 | R2 |
| Ammissione | 54/54 | 0 | R2 |
| Registro | 73/73 | 3 | R2 |
| Controllore | 306/306 | 5 | R2 |
| Adattatore LLM | 471/471 | 1 | R2-bis |
| Totale | **1.072/1.072** | **9** | |

La selezione delle mutazioni e le esclusioni sono quelle dell'autore. Lo strumento considera anche un timeout o un errore del sottoprocesso come rilevazione. La misura riguarda cinque moduli. Restano fuori cli.py, adapters.py, contracts.py e genome.py, oltre alla semantica dei prompt. Un test può rilevare ogni alterazione considerata e lasciare scoperto un requisito assente dalla specifica.
