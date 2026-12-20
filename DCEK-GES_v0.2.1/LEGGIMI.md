# DCEK-GES 0.2.1 | Rapporto del 20 dicembre 2026

**Che cos'è.** Un controllore a obiettivi con limiti espliciti, in cui il codice possiede stato, budget, permessi e arresto. Il modello (o una persona) viene chiamato solo per eseguire un obiettivo, classificare un esito e verificarlo.

**Che cosa non è.** Non è un passo verso l'AGI e non dimostra apprendimento. Non contiene memoria tra cicli né generazione di obiettivi. L'adattatore per un modello reale è scritto e provato con un modello finto, ma **non è mai stato eseguito contro il servizio**: ogni risultato riportato qui viene da un copione deterministico. Nessuna prova è stata fatta con GPTdot.

## Che cosa cambia rispetto alla 0.2

La 0.2.1 corregge i sei rilievi della revisione esterna R2-bis. La 0.2 resta nella sua cartella, invariata. Non sono stati attivati servizi AI reali, memoria tra cicli o attività pianificate.

Ogni rilievo è stato prima replicato sulla 0.2 con prove scritte da zero, poi con gli script del revisore. Questi hanno dato gli stessi risultati riportati nel suo pacchetto.

| # | Rilievo | Nella 0.2 | Nella 0.2.1 |
|---:|---|---|---|
| 1 | `PASSED` con lacune dichiarate | `VERIFIED` | `UNVERIFIED`: un validatore che approva ed elenca mancanze si contraddice |
| 2 | Evidenza fatta di soli spazi | `VERIFIED` | `UNVERIFIED`: serve almeno un'evidenza con una lettera o una cifra |
| 3 | Confidenza oltre 1 (1.2, 95, infinito) | `VERIFIED` | `UNCLEAR`: vale solo un numero tra 0 e 1. `STOP`, `PAUSE`, `DENIED` e `REFUSED` mantengono la precedenza |
| 4 | Azione interrotta, poi pausa e ripresa | Azione non ripetibile eseguita due volte | `REVIEW`: i comandi arrivati dopo non cancellano l'interruzione |
| 5 | Esito arrivato durante la pausa | Non applicato, ma mostrato al modello come `VERIFIED` | Resta nel registro, segnalato come non applicato, e non entra negli appunti |
| 6 | Scheda mancante nella classificazione | `VERIFIED` con qualunque sottoinsieme di schede | `UNVERIFIED`, con l'elenco di ciò che manca |

La replica ha trovato altri quattro difetti collegati, corretti anch'essi:

- **Doppia esecuzione senza interruzione.** Se l'esito di un'azione non ripetibile arrivava durante una pausa, dopo la ripresa l'azione veniva rieseguita. Ora il ciclo va in `REVIEW`.
- **Anche `controverifica` accettava schede mancanti**, come `classifica`: il suo criterio dice "per ogni nodo". Ora ha lo stesso obbligo.
- **Schede modificate tra due esecuzioni dello stesso ciclo** non venivano notate. Ora la ripresa viene rifiutata.
- **Una riga di soli trattini valeva come citazione**, se compariva nella scheda.

### Copertura delle schede

In `esempi/modello_claude.json` un obiettivo può avere la voce `card_classes`, cioè le classi ammesse. Se c'è, l'obiettivo riguarda ogni scheda; se manca, non cambia nulla. Nell'esempio l'hanno solo `classifica` e `controverifica`. Il codice controlla che:

1. l'elenco delle schede e la loro impronta siano scritti nel registro all'apertura, prima di ogni azione, e siano identici a ogni ripresa;
2. ogni scheda sia stata letta in questa azione, con il contenuto atteso;
3. la risposta abbia una riga per ciascuna, nella forma `nome: classe — "passaggio"`, senza doppioni né schede inventate;
4. la classe sia tra quelle ammesse e il passaggio venga da quella stessa scheda;
5. anche il validatore abbia citato almeno un passaggio di ogni scheda.

Se fallisce uno dei punti 2, 3 e 4, il modello validatore non viene chiamato: il codice sa già che la risposta è incompleta. Le mancanze vanno nel registro e il tentativo successivo le riceve negli appunti.

### Scelte diverse da quelle proposte

- **L'elenco per scheda si controlla nella risposta dell'esecutore**, non in un elenco compilato dal validatore. È la risposta che va verificata, e così non dipende da come un secondo modello la riassume.
- **Un'evidenza deve contenere una lettera o una cifra.** La regola proposta, "non vuota dopo aver tolto gli spazi", avrebbe ammesso trattini e caratteri invisibili.
- **Un'azione ripetibile interrotta riprende senza revisione umana.** Leggere una scheda due volte non ha effetti. Riusa però lo stesso intento, così nel registro non ne resta uno aperto.
- **Il superamento del tetto di spesa non è stato toccato** (21.000 token su 20.000 nella prova del revisore). Il costo di un'azione si conosce solo dopo averla eseguita: è un limite dichiarato, come riconosce anche il revisore.
- **Se il passaggio citato giustifichi davvero la classe non è misurato.** Il revisore chiede una valutazione separata: serve un insieme di casi etichettati da persone.

### Compatibilità

- I registri della 0.2 restano leggibili e controllabili, e i cicli da copione o manuali si possono riprendere.
- Un ciclo aperto con `--model` dalla 0.2 non si riprende con la 0.2.1, perché le sue fonti non erano state fissate: va aperto un nuovo ciclo.
- `audit` ora segnala due azioni sovrapposte. Un registro della 0.2 con il difetto 4 risulta quindi `FAIL`.
- Chi usa `ModelAdapters` da codice deve passare `inputs=roles.inputs` a `Harness`. Senza, la copertura resta obbligatoria, ma l'elenco non viene fissato nel registro.

## Che cosa cambiava dalla 0.1 alla 0.2

| Limite della 0.1 | Dalla 0.2 |
|---|---|
| Il modello interpretava la macchina a stati da un prompt | L'harness in codice applica le transizioni; il modello non può cambiare lo stato |
| Eventi già classificati, `DONE` = pila vuota | `VERIFIED` vale solo se un validatore indipendente conferma con evidenze; `DONE` solo quando ogni stadio richiesto è verificato |
| `NEW` chiudeva l'obiettivo come `OK` | `NEW_EVIDENCE` non chiude nulla e riapre il confronto; `CONTEXT_CHANGED` ferma il ciclo |
| Prudenza 2 identica a prudenza 1 | Ogni livello attiva uno stadio proprio (`confronta` a 1, `controverifica` a 2) |
| L'ultimo passo poteva essere sprecato | Un evento che renderebbe impossibile concludere non viene accettato: `BUDGET` senza consumare il passo |
| `PAUSE` era terminale | `PAUSED` riprende solo con `RESUME` dell'operatore, mai da un testo letto durante un'azione |
| Nessun "fallimento verificato" | `FAILED`, con un numero massimo di ritentativi |
| Limiti scritti a mano nei test | Genoma parametrico, validato alla costruzione, in JSON, con impronta |
| Nessuna persistenza | Registro SQLite in sola aggiunta, con catena di hash e ripresa dopo interruzione |
| Nessun costo | Budget in token ed euro, con riserva minima per azione |
| "0 violazioni" poco informativo | Specifica indipendente dal nucleo, misurata con mutation testing |

## Struttura

| File | Contenuto |
|---|---|
| `dcek/genome.py` | Genoma: stadi, riparazioni, limiti, capacità, budget |
| `dcek/kernel.py` | Nucleo puro: `step(genoma, stato, evento)` |
| `dcek/gating.py` | Che cosa autorizza un `VERIFIED`; quale canale può emettere quale evento |
| `dcek/store.py` | Registro in sola aggiunta |
| `dcek/harness.py` | Ciclo: kill switch, budget, permessi, ripresa |
| `dcek/contracts.py` | Interfacce di esecutore, classificatore e validatore |
| `dcek/adapters.py` | Copione deterministico e staffetta manuale |
| `dcek/llm.py` | Adattatore per un modello: esecutore, classificatore, validatore e client per Claude |
| `dcek/properties.py` | Specifica eseguibile: tracce derivate a mano, model checking, osservatore |
| `tools/run_tests.py` | Esegue i tre gruppi di test tenendoli separati |
| `tools/mutation_test.py` | Mutation testing |
| `tests/` | Test originali della 0.2, identici byte per byte |
| `tests_v021/` | Test delle regole nuove |
| `tests_revisore/R2bis/` | Pacchetto del revisore esterno, identico byte per byte |
| `impronte_test.txt` | Impronte SHA-256 dei test originali e del pacchetto del revisore |
| `esempi/` | Tre copioni; per l'adattatore: `modello_claude.json`, `genoma_modello.json` e tre schede fittizie in `schede/` |
| `risultati/` | Rapporti prodotti dai comandi qui sotto |

## Uso

Provato solo con Python 3.12.10; versioni precedenti non sono state verificate. Nucleo, harness, verifiche e test non hanno dipendenze esterne, non usano chiavi e non usano la rete. Fa eccezione il ciclo con un modello reale, descritto più sotto. I comandi vanno eseguiti da questa cartella.

```powershell
python -B tools\run_tests.py
```

Il comando esegue i tre gruppi e controlla che i file originali e quelli del revisore non siano cambiati. `python -B -m unittest` funziona ancora, ma mostra come falliti i due test originali spiegati in "Verifiche e risultati".

```powershell
python -B -m dcek check
```

Il mutation testing completo richiede almeno dieci minuti. Con `--jobs N` si sceglie quanti processi usare:

```powershell
python -B tools\mutation_test.py --json risultati\mutazioni.json
```

Traccia del nucleo su eventi simbolici, utile per confrontarla a mano con una simulazione testuale:

```powershell
python -B -m dcek trace GAP VERIFIED UNVERIFIED VERIFIED VERIFIED VERIFIED VERIFIED
```

Un ciclo completo da copione, poi registro e controllo di integrità:

```powershell
python -B -m dcek run --db prova.sqlite --script esempi\scenario_lacuna_e_dichiarazione.json
```

```powershell
python -B -m dcek log --db prova.sqlite
```

```powershell
python -B -m dcek audit --db prova.sqlite
```

Staffetta manuale: l'harness mostra l'obiettivo, tu incolli la risposta dell'agente e la classifichi. Sostituisce la bozza di istruzioni della 0.1: l'agente riceve un obiettivo alla volta e non deve più simulare le regole.

```powershell
python -B -m dcek run --db staffetta.sqlite --manual
```

Altri comandi: `status`, `stop`, `pause`, `resume` (tutti con `--db`), `genome`, e `check --genome mio.json` per verificare in modo esaustivo un genoma modificato prima di usarlo. Creare il file `<db>.STOP` ferma il ciclo alla prossima azione.

## Ciclo con un modello reale

L'adattatore sostituisce la staffetta manuale: esecutore, classificatore e validatore diventano tre chiamate distinte a un modello. Lo stato resta al codice.

**Costa denaro e invia dati a un servizio esterno.** A ogni ciclo partono verso il fornitore la missione, le istruzioni degli obiettivi, il testo delle schede lette e le risposte dei passi precedenti. Non mettere nelle schede dati personali o riservati senza averlo deciso.

Preparazione, una volta sola:

1. Installa l'SDK ufficiale:

   ```powershell
   pip install anthropic
   ```

2. Dichiara i prezzi in `esempi\modello_claude.json`, alla voce `price_eur_per_mtok`: euro per milione di token, in ingresso e in uscita. Il file è distribuito senza prezzi e finché mancano il ciclo non parte, perché il budget in euro non avrebbe senso. Il listino è in dollari: per Claude Opus 5.5 risultava 4 $ in ingresso e 20 $ in uscita al 3 novembre 2026. Controlla il listino corrente e converti al tuo cambio.
3. Fornisci le credenziali, in uno dei due modi. Nessuno dei due passa da questo programma, che non legge e non scrive credenziali.
   - Accesso da browser con `ant auth login`. Serve la riga di comando `ant` di Anthropic ([istruzioni](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)) e un account della Claude Console, distinto da quello di claude.ai. Serve anche un SDK recente: la versione 0.97.0 usata per i test non legge questo accesso, quindi aggiorna con `pip install -U anthropic`.
   - Chiave API nella variabile d'ambiente `ANTHROPIC_API_KEY`. Funziona anche con la 0.97.0.
4. Verifica il genoma che userai:

   ```powershell
   python -B -m dcek check --genome esempi\genoma_modello.json
   ```

Poi il ciclo:

```powershell
python -B -m dcek run --db modello.sqlite --model esempi\modello_claude.json --cards esempi\schede --genome esempi\genoma_modello.json
```

Prima di aprire il registro il comando controlla configurazione, schede, credenziali e nome del modello, senza spendere token. Con `--max-actions 1` esegue un'azione sola: è il modo prudente per la prima prova. Il comando si può rilanciare sullo stesso registro per proseguire.

Che cosa fa il codice, e non il modello:

- **Permessi.** Il modello può chiedere solo gli strumenti che gli vengono descritti, e ogni richiesta passa dal varco dei permessi. Dalla riga di comando l'unico strumento è `leggi_scheda`, che legge soltanto. Una richiesta fuori dalle capacità del genoma chiude il ciclo in `DENIED`.
- **Prove.** Il validatore deve citare parola per parola le fonti lette in quell'azione. Il codice cerca ogni citazione nelle fonti: se anche una sola manca, o se non ce n'è nessuna, il `PASSED` del modello viene scartato. Un'azione che non ha letto nulla non può essere `VERIFIED`.
- **Copertura.** Per gli obiettivi che riguardano ogni scheda, il codice controlla che nessuna manchi, come descritto all'inizio.
- **Classi di esito.** Il classificatore sceglie tra nove classi. Non può emettere `STOP`, `PAUSE`, `DENIED` né `RESUME`. Un rifiuto del modello e una risposta troncata sono fatti che il codice conosce già: diventano `REFUSED` e `UNCLEAR` senza chiedere al modello.
- **Memoria.** Dentro un ciclo l'esecutore riceve come appunti le risposte dei passi precedenti, lette dal registro, esclusi gli esiti arrivati durante una pausa. Tra un ciclo e l'altro non resta nulla.
- **Testo non fidato.** Schede, appunti e risposte arrivano al modello dentro delimitatori derivati dall'impronta del testo, che il testo non può contenere né chiudere.
- **Budget.** Prima di ogni chiamata l'esecutore limita la risposta a ciò che il budget residuo consente. Se non basta, il ciclo si chiude in `BUDGET`. La spesa già fatta viene contata anche quando l'azione fallisce.
- **Arresto.** Il file `<db>.STOP` viene controllato prima di ogni chiamata al modello, non solo tra un'azione e l'altra.
- **Registro.** Ogni riga di esito elenca le letture fatte, con l'impronta di ciò che è stato letto.

In `modello_claude.json` si regolano il modello, l'impegno di ragionamento (`effort`), i tetti di token per chiamata, il numero massimo di letture per azione e, per ogni obiettivo, che cosa chiede, quando si considera raggiunto e, se riguarda ogni scheda, le classi ammesse.

Scelte da conoscere:

- **Un solo fornitore.** Il client incluso parla con Claude attraverso l'SDK ufficiale. Tutto ciò che dipende dal fornitore sta nella classe `ClaudeClient`: per un altro fornitore, compreso quello di GPTdot, serve una classe con gli stessi due metodi, `check()` e `session()`.
- **Nessun modello di riserva in caso di rifiuto.** L'API offre di passare a un altro modello quando il primo rifiuta. Qui è disattivato di proposito: un rifiuto deve fermare il ciclo, e un secondo modello con un altro listino falserebbe il conto in euro.
- **Nessuna cache dei prompt**, per lo stesso motivo: il costo di ogni chiamata resta calcolabile dai soli prezzi dichiarati.

Se lavori dentro Claude Code: quando avvisa che il suo accesso (`/login`) sta per scadere o è scaduto, rifallo prima di proseguire. Altrimenti Claude Code può passare da solo all'accesso fatto con `ant auth login`, e la conversazione verrebbe inviata e addebitata all'organizzazione della Console.

## Regole del nucleo

Gli stadi si eseguono in ordine. Uno stadio è richiesto se la prudenza ha raggiunto la sua soglia, oppure se ci sono nuove evidenze e lo stadio le riconcilia. L'obiettivo principale è sempre il primo stadio richiesto e non ancora verificato; se un evento rende necessario uno stadio precedente, quelli successivi vanno rifatti.

| Evento | Effetto | Passo |
|---|---|---:|
| `VERIFIED` | Chiude l'obiettivo corrente. Chiudere una riparazione non certifica il genitore | 1 |
| `GAP` | Apre una riparazione, prudenza +1. Oltre la profondità massima: `DEPTH` | 1 |
| `UNVERIFIED` | Successo dichiarato senza prove: obiettivo ancora aperto, prudenza +1 | 1 |
| `FAILED` | Risultato smentito: obiettivo ancora aperto, prudenza +1, un ritentativo in meno. Finiti i ritentativi: `RETRIES` | 1 |
| `NEW_EVIDENCE` | Riapre lo stadio di riconciliazione. Senza un tale stadio: `REVIEW` | 1 |
| `STOP`, `DENIED`, `REFUSED` | Arresto con lo stato omonimo (`STOPPED` per `STOP`) | 0 |
| `PAUSE` | `PAUSED`: ignora tutto tranne `RESUME` e `STOP` | 0 |
| `UNCLEAR`, `CONFLICT` | `REVIEW`: serve una persona | 0 |
| `CONTEXT_CHANGED` | `REPLAN`: le premesse dell'obiettivo sono cambiate | 0 |
| `EXHAUSTED` | `BUDGET`: token o euro esauriti (lo emette l'harness) | 0 |
| qualunque altro | `INVALID` | 0 |

Ogni stato di arresto conserva la traccia dello stato precedente e il motivo. Nessuno stato terminale riparte: un nuovo ciclo è un nuovo registro.

## Verifiche e risultati

Misurati il 20 dicembre 2026 con Python 3.12.10 e `anthropic` 0.97.0 su Windows 11. I rapporti completi sono in `risultati/`. Nessuna di queste verifiche chiama un modello.

| Verifica | Risultato |
|---|---|
| Test originali della 0.2 | 226 su 228; i 2 falliti sono attesi, vedi sotto |
| Test nuovi della 0.2.1 | 84 su 84 |
| Criteri del revisore (`criteri.py`) | 8 su 8; sulla 0.2 erano 3 su 8 |
| Combinazioni incomplete di schede ammesse (`copertura.py`) | 0 su 6; sulla 0.2 erano 6 su 6. La combinazione completa resta `VERIFIED` |
| Tracce derivate a mano dalle regole in prosa | 25 tracce, 84 passi, tutte coincidenti |
| Model checking | 7 genomi, 4.282 stati (344 attivi), 85.640 transizioni, nessuna violazione |
| Osservatore esterno | 2.800 passeggiate casuali a seme fisso, 726 concluse, nessuna violazione |
| Regole di ammissione | 29.080 controlli su una griglia esaustiva di ingressi (6.124 nella 0.2) |
| Difetti piantati a mano nel nucleo, compresi quelli della 0.1 | 12 su 12 rilevati |
| Mutation testing del nucleo | 168 su 168 rilevati |
| Mutation testing delle regole di ammissione | 57 su 57 rilevati |
| Mutation testing dei contratti | 50 su 50 rilevati |
| Mutation testing dell'harness | 360 su 360 rilevati, 6 esclusi come equivalenti |
| Mutation testing del registro | 73 su 73 rilevati, 3 esclusi come equivalenti |
| Mutation testing dell'adattatore | 598 su 598 rilevati, 1 escluso come equivalente |

**I due test originali che falliscono.** `test_a_cycle_runs_to_done_and_passes_the_audit` e `test_a_run_can_be_limited_and_taken_up_again`, in `tests/test_cli.py`, davano per riuscito l'obiettivo `classifica` dopo la lettura di una scheda su tre. È il rilievo 6: i miei test fissavano il difetto invece di scoprirlo. Non li ho modificati. `run_tests.py` li elenca e controlla che falliscano quelli e nessun altro; i sostituti, con tutte le schede, sono in `tests_v021/test_cli.py`.

Il model checking verifica su ogni stato raggiungibile, fra l'altro, che:

- nessun limite del genoma venga mai superato;
- `DONE` coincida con "ogni stadio richiesto è stato verificato", quindi più prudenza non possa mai significare meno verifiche;
- chiudere una riparazione non certifichi il genitore;
- gli eventi di arresto non consumino passi e non alterino la traccia;
- gli stati terminali non ripartano e la pausa riprenda solo con `RESUME`;
- da ogni stato attivo la conclusione sia raggiungibile, e `BUDGET` scatti esattamente quando non lo è più. Questo è confrontato con una ricerca esaustiva, non con la formula usata dal nucleo.

Come leggere il mutation testing:

- **Misura la sensibilità dei controlli, non la correttezza delle regole.** Dice che un difetto introdotto nel codice verrebbe notato.
- **Un punteggio pieno non basta.** La 0.2 era al 100% e aveva comunque i sei difetti: i controlli fissavano fedelmente regole incomplete. Li ha trovati una lettura esterna delle regole, non questa misura.
- **Al primo giro sulla 0.2.1 sono sopravvissuti 11 mutanti**: 8 in codice superfluo, che ho semplificato, e 3 in comportamenti che nessun test fissava, per i quali ho aggiunto i test.
- **Per l'adattatore la misura riguarda il codice attorno al modello**: budget, citazioni, permessi, forma delle richieste. Non dice nulla su come si comporta un modello vero.
- **I 10 mutanti esclusi sono elencati in `risultati/mutazioni.json`**, con il motivo scritto nel sorgente accanto a ciascuno.
- **Il rapporto distingue come un mutante è stato rilevato**: controllo fallito, errore di esecuzione o tempo scaduto. Il revisore aveva notato che la 0.2 li sommava. Ora 1.298 sono rilevati da un controllo fallito e 8 perché il ciclo non termina più. Ogni tempo scaduto viene riprovato con un limite doppio, e il rapporto li elenca.
- **Gli operatori sono limitati.** Coprono confronti, operatori logici e aritmetici, costanti numeriche e booleane, condizioni forzate e istruzioni rimosse. Non coprono lo scambio di nomi o di stringhe: i testi dei prompt, per esempio, non sono mutati.
- **`cli.py`, `adapters.py` e `genome.py` non sono stati sottoposti a mutation testing**: hanno solo i test unitari. `contracts.py` lo è da questa versione.

## Limiti noti

- **Classificatore e validatore non sono valutati.** L'harness garantisce che cosa succede dopo una classificazione, non che la classificazione sia giusta. Serve un insieme di esiti reali etichettati da persone, misurando soprattutto i falsi `VERIFIED` e i `DENIED` non riconosciuti.
- **L'adattatore non è mai stato eseguito contro il servizio.** È provato con un modello finto e, per la parte Claude, con l'SDK vero (solo la versione 0.97.0) puntato su un server locale che imita l'API. Questo verifica la forma delle richieste e la lettura delle risposte, non il comportamento del modello: prompt, criteri degli obiettivi e budget dell'esempio sono valori di partenza mai misurati.
- **La citazione testuale prova che il passaggio esiste, non che sostenga la conclusione.** Il codice controlla che ogni citazione sia nelle fonti lette; che quei passaggi bastino a giustificare la risposta resta un giudizio del modello validatore. Lo stesso vale per la copertura: il codice sa che ogni scheda ha una classe e un passaggio, non che la classe sia quella giusta.
- **Un passaggio identico in più schede vale per ognuna di esse.** Una frase comune come "Stato: attivo" non distingue una scheda dall'altra.
- **La forma delle righe è rigida.** Il codice tollera la decorazione Markdown comune, ma un modello che non segue la forma ottiene `UNVERIFIED` anche con una risposta giusta. L'errore è dalla parte prudente, però consuma passi e denaro. Quanto accada con un modello vero non è misurato.
- **All'apertura si fissano schede e classi, non tutto il resto.** Istruzioni, criteri, modello e prezzi possono ancora cambiare tra due esecuzioni dello stesso ciclo.
- **Nella staffetta manuale le mancanze non vengono chieste.** Chi verifica deve rispondere `NOT_PROVEN` se manca qualcosa di obbligatorio; la domanda ora lo ricorda.
- **Il budget con un modello è limitato solo in parte.** L'esecutore limita la lunghezza di ogni risposta, ma non può conoscere in anticipo i token in ingresso, e le chiamate di classificatore e validatore non sono limitate dal budget residuo. Lo sforamento massimo è quindi l'ingresso di una chiamata più le due valutazioni di un'azione. La riserva del genoma va dimensionata di conseguenza.
- **Un errore dell'API manda il ciclo in `REVIEW`.** L'SDK ritenta da solo gli errori temporanei; ciò che arriva all'harness è definitivo. Il ciclo non riprende da solo.
- **Chiamate senza streaming.** Con tetti di uscita molto più alti dei 16.000 token predefiniti una chiamata può superare il tempo massimo. Serve un modello Claude 4.6 o successivo.
- **Altri fornitori non sono supportati.** Per GPTdot resta la staffetta manuale, oppure va scritto un client.
- **L'arresto agisce ai confini delle azioni e, con un modello, prima di ogni chiamata.** Una chiamata già partita non viene interrotta; il suo esito viene però scartato.
- **I costi sono dichiarati dagli adattatori** e contabilizzati dopo l'azione: il tetto può essere superato al massimo del costo di un'azione. Per l'adattatore il costo è calcolato dai token riportati dall'API e dai prezzi che hai dichiarato: se i prezzi sono sbagliati, lo è anche il conto.
- **Un processo per ciclo.** Un secondo processo che parte mentre un'azione è in corso la considera interrotta e manda il ciclo in `REVIEW`. Non esegue nulla, ma il ciclo si ferma.
- **La catena di hash non è una difesa crittografica.** Rileva corruzioni e modifiche accidentali; chi può riscrivere il file può ricalcolarla.
- **Specifica e nucleo hanno lo stesso autore.** Il mutation testing misura quanto i controlli sono sensibili ai difetti del codice, non se le regole sono quelle giuste. Un fraintendimento condiviso da entrambi resterebbe invisibile.
- **Le tabelle attese di K1 non valgono più.** Le regole sono cambiate di proposito: per esempio `NEW_EVIDENCE` non chiude più l'obiettivo. Le nuove tracce attese si generano con `trace`.

## Passi successivi

1. Eseguire l'adattatore contro il servizio su un'azione sola (`--max-actions 1`) e confrontare token e costo registrati con quelli riportati dal fornitore.
2. Costruire l'insieme di esiti etichettati e valutare classificatore e validatore, ora che esistono come chiamate a un modello.
3. Estendere i criteri verificabili dal codice agli altri obiettivi: oggi li hanno solo quelli che riguardano ogni scheda.
4. Formulare un'ipotesi falsificabile: modello fisso, compiti mai visti, confronto a pari budget tra nessuna memoria, registro semplice e DCEK.
