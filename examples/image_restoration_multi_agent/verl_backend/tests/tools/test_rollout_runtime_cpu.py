"""Exercise the r12 phase hooks and actual candidate protocol using two CPU stand-ins."""

import asyncio
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import yaml
from PIL import Image

from verl.tools import restoration_tool as rt
from verl.tools.schemas import OpenAIFunctionToolSchema


def test_rollout_cycle(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[3]
    path = next((root / 'old_verl_grpo/config/tool_config/v2').glob('*_r12.yaml'))
    config = yaml.safe_load(path.read_text())
    item = config['tools'][0]
    cfg = item['config']
    stub = tmp_path / 'worker.py'
    stub.write_text('''import json, sys, shutil
model = sys.argv[sys.argv.index('--model')+1]
print('READY_JSON='+json.dumps(dict(status='ready',models=[model])), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    shutil.copyfile(req['input'],req['output'])
    print('RESULT_JSON='+json.dumps(dict(status='success',request_id=req['request_id'],
        model=model,output_path=req['output'])),flush=True)
''')
    for key in ('output_dir', 'identity_iqa_cache_dir', 'tool_result_cache_dir'):
        cfg[key] = str(tmp_path / key)
    cfg.update(tool_registry_path=str(root / 'config/tools.yaml'), restoration_entrypoint=str(stub),
               use_iqa=False, candidate_timeout_seconds=4)
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setitem(sys.modules, 'restoration_tools.agent_tools', SimpleNamespace(RestorationToolkit=lambda **kw: Mock()))
    monkeypatch.setattr(rt.torch.cuda, 'device', lambda dev: nullcontext())
    monkeypatch.setattr(rt, '_runtime_pool_instance', None)
    monkeypatch.setattr(rt, '_runtime_pool_config_key', None)
    tool = rt.RestorationTool(cfg, OpenAIFunctionToolSchema.model_validate(item['tool_schema']))
    image = tmp_path / 'source.png'
    Image.new('RGB', (5, 6), 'blue').save(image)

    async def cycle():
        assert rt.preload_restoration_models_for_sampling(str(path))
        pool = rt._runtime_pool_instance
        candidates = pool.candidates
        try:
            assert tool.runtime_pool is pool and pool.scheduler is not None
            assert all(candidates.is_loaded(w.device, 'focal_dehaze') for w in pool.workers)
            results = await asyncio.gather(*(tool._run_action_and_score(
                action, str(image), str(tmp_path), str(i)) for i, action in enumerate(
                ['focalnet_dehaze', 'nafnet_denoise', 'focalnet_dehaze'])))
            assert [r['model'] for r, _ in results] == ['focal_dehaze', 'nafnet_denoise', 'focal_dehaze']
            assert all(Path(r['output_path']).read_bytes() == image.read_bytes() for r, _ in results)
        finally:
            await rt.drain_restoration_requests()
            rt.unload_restoration_models_after_sampling()
        assert not any(candidates.is_loaded(w.device, 'focal_dehaze') for w in pool.workers)

    try:
        asyncio.run(cycle())
        asyncio.run(cycle())
        for worker in tool.runtime_pool.workers:
            assert worker.toolkit.park_models_on_cpu.call_count == 2
    finally:
        if rt._runtime_pool_instance:
            rt._runtime_pool_instance._executor.shutdown()
