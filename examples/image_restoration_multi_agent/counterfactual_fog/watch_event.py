"""Wait on a log milestone or the exit of the specific tracked process."""
from pathlib import Path
import ctypes, os, sys, time, select
root=Path(os.environ['CF_ROOT']); d=root/sys.argv[1]; log=d.with_suffix('.log'); pid=int((d/'device.txt').read_text().split()[0]); deadline=time.monotonic()+int(sys.argv[3]); marker=sys.argv[2]
lib=ctypes.CDLL(None); fd=lib.inotify_init(); assert lib.inotify_add_watch(fd,os.fsencode(log),2|8)>=0
try:
    pf=fd if Path(f"/proc/{pid}").exists() else None
except ProcessLookupError:
    pf=None
while pf is not None and marker not in log.read_text(errors='replace') and time.monotonic()<deadline:
    ready=select.select([fd],[],[],max(0,deadline-time.monotonic()))[0]
    if not ready or not Path(f"/proc/{pid}").exists():break
    if int.from_bytes(os.read(fd,65536)[4:8],"little") & 8: break
print(time.strftime('%H:%M:%S'),[(p.name,p.stat().st_size) for p in d.glob('*.jsonl')]);print(log.read_text(errors='replace')[-900:])
