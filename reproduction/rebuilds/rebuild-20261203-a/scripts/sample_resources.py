import datetime,json,subprocess,time
from pathlib import Path
root=Path.cwd()
end=time.monotonic()+80*60
out=root/'logs/resource_samples.jsonl'
while time.monotonic()<end:
  output=subprocess.check_output(['nvidia-smi','-i','4,5','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  cards=[list(map(int,line.split(','))) for line in output.splitlines() if line]
  size=int(subprocess.check_output(['du','-s','-B1',str(root)]).split()[0])
  with out.open('a') as f:
    f.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'root_allocated_bytes':size,'gpu_index_used_mib_utilization_pct':cards})+'\n')
  if all((root/'jobs'/(kind+'_rebuild_accept.exit')).exists() for kind in ('gs','bc')): break
  time.sleep(30)
