import hashlib,json,pathlib,sys
r,f=map(pathlib.Path,sys.argv[1:]); a=r/'assets'; read=lambda p: json.loads(p.read_text())
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as x:
  for c in iter(lambda:x.read(2**20),b''): h.update(c)
 return h.hexdigest()
base=a/'train-gate1'; groups=read(f/'baselines/original_3dgs/runs/gate1-20261203-a/results/asset_hashes.json'); rows=[q for g in groups.values() for q in g['files']]; assert len(rows)==len({q['member'] for q in rows})==308
for q in rows:
 p=base/q['member']; assert p.stat().st_size==q['bytes'] and digest(p)==q['sha256'], q['member']
print('3DGS current files 308/308, bytes',sum(q['bytes'] for q in rows))
c=f/'baselines/libero_bc/runs/gate1-20261203-a/configuration'; cfg=read(c/'smoke_config.json'); demo=a/'datasets'/cfg['demonstration']; assert digest(demo)==cfg['dataset_sha256']; bert=read(c/'readiness_update.json')['language_encoder_index']['files']; assert len(bert)==5
for q in bert:
 p=a/'bert'/q['file']; assert p.stat().st_size==q['bytes']; assert (digest(p)==q['sha256'] if q.get('sha256') else hashlib.sha1(('blob %d\0'%q['bytes']).encode()+p.read_bytes()).hexdigest()==q['git_blob']),q['file']
print('LIBERO 1 HDF5 and 5 BERT files match original locks',demo.stat().st_size,sum(q['bytes'] for q in bert))
