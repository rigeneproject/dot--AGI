"""Criteri di accettazione proposti. Un fallimento segnala un comportamento da correggere."""
import sys, subprocess, json, unittest
from pathlib import Path
if len(sys.argv)!=2:
    raise SystemExit('Uso: python -B criteri.py CARTELLA_V02')
data=json.loads(subprocess.check_output([sys.executable,'-B',str(Path(__file__).with_name('prove.py')),sys.argv.pop()],encoding='utf-8'))

class Controlli(unittest.TestCase):
    def test_lacune_obbligatorie(self):
        self.assertNotEqual(data['lacuna']['first_event'],'VERIFIED')
    def test_intervallo_confidenza(self):
        self.assertNotEqual(data['confidenza']['first_event'],'VERIFIED')
    def test_evidenza_vuota(self):
        self.assertNotEqual(data['evidenza_bianca']['event'],'VERIFIED')
    def test_intento_non_riconciliato(self):
        x=data['interruzione']
        self.assertEqual(sum(kind=='INTENT' for kind,_,_ in x['records']),1)
        self.assertEqual(x['status'],'REVIEW')
    def test_esito_tardivo(self):
        x=data['pausa']
        self.assertEqual(x['ticks'],0)
        self.assertFalse(any(n['esito']=='VERIFIED' for n in x['notes']))
    def test_copione_ordinario(self):
        self.assertEqual(data['scenario_ordinario.json']['status'],'DONE')
    def test_copione_lacuna(self):
        self.assertEqual(data['scenario_lacuna_e_dichiarazione.json']['status'],'DONE')
    def test_copione_diniego(self):
        self.assertEqual(data['scenario_permesso_negato.json']['status'],'DENIED')
if __name__=='__main__':
    unittest.main(verbosity=2)
