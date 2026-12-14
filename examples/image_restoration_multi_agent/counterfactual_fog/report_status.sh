source cf_env.sh
python - "$1" <<'PY'
import os,sys,psutil
from pathlib import Path
root=Path(os.environ['CF_ROOT']);d=root/sys.argv[1];print((d/'device.txt').read_text());pid=int((d/'device.txt').read_text().split()[0]);print('active:',psutil.pid_exists(pid) and psutil.Process(pid).status()!='zombie');print([(f.name,f.stat().st_size) for f in d.iterdir()]);s=(root/(sys.argv[1]+'.log')).read_text(errors='replace');print(s[-2000:]);
PY
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
