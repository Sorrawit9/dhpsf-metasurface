from pathlib import Path
p=Path(r'C:\Users\User\Downloads\dhpsf_research\unitcell_sim\continue_n22_longrun.py')
s=p.read_text()
a=s.index('  while not mesh.exists():');b=s.index('  m=json.loads(mesh.read_text());',a)
s=s[:a]+'''  wait_started=time.time()
  while not mesh.exists():
   stopcheck()
   if time.time()-wait_started>21600:raise RuntimeError('Mesh output not available after 6h; no duplicate simulation launched')
   state=B/'library_n22_mesh_spotcheck_20261018/dx833/STATUS.json'
   if state.exists():
    age=time.time()-state.stat().st_mtime
    latest=json.loads(state.read_text())
    status('WAITING_FOR_ACTIVE_MESH_SESSION',latest_mesh=latest,status_age_s=age)
    if age>2700:raise RuntimeError('Mesh status unchanged for 45min; no duplicate run launched. Inspect active session.')
   else:status('WAITING_FOR_ACTIVE_MESH_SESSION')
   time.sleep(30)
''' + s[b:]
p.write_text(s)
print('Supervisor waits for active session without launching duplicate mesh runs')
