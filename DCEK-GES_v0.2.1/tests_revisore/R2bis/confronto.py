"""Confronta due ZIP, escludendo solo le voci di directory e i metadati ZIP."""
import hashlib,zipfile,sys,json
def load(path):
    with zipfile.ZipFile(path) as z:
        if len(set(z.namelist()))!=len(z.namelist()): raise ValueError('Nomi duplicati')
        return dict(zip_sha256=hashlib.sha256(open(path,'rb').read()).hexdigest(),
                    files={f:hashlib.sha256(z.read(f)).hexdigest() for f in z.namelist() if not f.endswith('/')})
old,new=map(load,sys.argv[1:])
a,b=old['files'],new['files']
print(json.dumps(dict(old=old,new=new,identical=sum(a[k]==b[k] for k in set(a)&set(b)),
                      differences=sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k))),indent=2))
