"""Verifica una condizione necessaria del caso classifica, non la correttezza semantica."""
import json,sys
report=json.load(open(sys.argv[1],encoding='utf-8'))
expected=set(report['all_cards'])
violations=[]
for row in report['results']:
    if row['case']!='citazioni_autentiche': continue
    missing=expected-set(row['read'])
    if missing and row['event']=='VERIFIED':
        violations.append(dict(read=row['read'],missing=sorted(missing)))
print(json.dumps(dict(criterion=report['criterion'],missing_but_verified=violations),ensure_ascii=False,indent=2))
sys.exit(int(bool(violations)))
