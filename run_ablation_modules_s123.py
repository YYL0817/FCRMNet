#!/usr/bin/env python3
"""Run only UIEB no_glca/no_ccfr/no_bacc at seed 123, in that order.

Place this file in /home/yyl/CV1/A/FGDPA9B and activate FGDPA.
  python run_ablation_modules_s123.py check
  python -u run_ablation_modules_s123.py run

Uses the existing FCRMNet_revision_v1/revision.py API, prepared plan, configs,
source locks, training entry point, completion checks and test evaluator.
Does not modify the existing package or plan. No prepare step is needed.
Completed jobs are reused. An incomplete training record stops the queue;
--restart-incomplete explicitly starts a NEW experiment without deleting it.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

TARGETS = (
    ('UIEB_no_glca_s123', 'no_glca', 'w/o GLCA'),
    ('UIEB_no_ccfr_s123', 'no_ccfr', 'w/o CCFR'),
    ('UIEB_no_bacc_s123', 'no_bacc', 'w/o BACC'),
)
GROUP = 'modules_s123'


def load_api(root):
    package = root / 'FCRMNet_revision_v1'
    path = package / 'revision.py'
    if not path.is_file():
        raise FileNotFoundError('Existing revision package not found: ' + str(path))
    sys.path.insert(0, str(package))
    spec = importlib.util.spec_from_file_location('_existing_fcrmnet_revision', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for name in ('load_plan', 'verify_dataset_lists', 'selected', 'run', 'evaluate',
                 'yaml_read', 'sha', 'experiment_for'):
        if not callable(getattr(module, name, None)):
            raise RuntimeError('Unsupported revision.py interface: missing ' + name)
    original_selected = module.selected

    def selected(plan, group):
        if group != GROUP:
            return original_selected(plan, group)
        ids = [row['id'] for row in plan['jobs']]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate job IDs in prepared plan')
        lookup = {row['id']: row for row in plan['jobs']}
        missing = [job_id for job_id, _, _ in TARGETS if job_id not in lookup]
        if missing:
            raise ValueError('Prepared plan is missing selected jobs: ' + repr(missing))
        return [lookup[job_id] for job_id, _, _ in TARGETS]

    # Override only this imported module in the wrapper process. Child training
    # runs the original revision.py train-one --job <exact ID> unchanged.
    module.selected = selected
    return module


def validate(api, args):
    plan = api.load_plan(args)  # Enforces all original source/config/package locks.
    jobs = api.selected(plan, GROUP)
    for job, (job_id, kind, _) in zip(jobs, TARGETS):
        cfg = api.yaml_read(job['config'])
        if job['id'] != job_id or job['dataset'] != 'UIEB' or job['kind'] != kind or job['seed'] != 123:
            raise ValueError('Unexpected job identity: ' + repr(job))
        if int(cfg['train']['seed']) != 123 or cfg['revision']['kind'] != kind:
            raise ValueError('Config seed/removal mismatch: ' + job_id)
        expected_variant = 'fgdpa9b_ablation' if kind in ('no_glca', 'no_ccfr') else 'uie_smfa_rela'
        if cfg['model']['variant'] != expected_variant:
            raise ValueError('Unexpected model variant: ' + job_id)
        if kind in ('no_glca', 'no_ccfr'):
            expected_removal = 'no_rela' if kind == 'no_glca' else 'no_smfa'
            if cfg['model'].get('ablation') != expected_removal:
                raise ValueError('Unexpected removed module: ' + job_id)
        if (cfg['model'].get('pretrained') or cfg['model'].get('need_slim')
                or cfg['model']['type'] != 'original' or int(cfg['model']['channels']) != 12
                or int(cfg['train']['epoch']) != 1000 or int(cfg['train']['batch_size']) != 4
                or float(cfg['train']['lr']) != 0.001 or cfg['train'].get('warmup', False)):
            raise ValueError('Training recipe differs from the prepared paper protocol: ' + job_id)
    marker = args.work_root / 'preflight_pass.json'
    if not marker.is_file():
        raise FileNotFoundError('Existing preflight record missing. Run FCRMNet_revision_v1/revision.py check --device cuda first.')
    passed = json.loads(marker.read_text())
    if passed.get('plan_sha256') != api.sha(args.work_root / 'plan.json'):
        raise RuntimeError('Prepared plan differs from preflight. Run the existing revision.py check before training.')
    if passed.get('source_lock_sha256') != api.sha(args.work_root / 'source_lock.json'):
        raise RuntimeError('Source lock differs from preflight')
    checked = {r['kind'] for r in passed.get('checks', [])}
    if not {'no_glca', 'no_ccfr', 'no_bacc'}.issubset(checked):
        raise RuntimeError('Existing preflight does not cover all three removals')
    if args.device.startswith('cuda') and not str(passed.get('device', '')).startswith('cuda'):
        raise RuntimeError('The existing preflight was not performed on CUDA')
    api.verify_dataset_lists(args, plan)
    return plan, jobs


def gpu_idle(device):
    if not device.startswith('cuda'):
        return
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0].strip()
    gpu = visible or '0'
    try:
        p = subprocess.run(['nvidia-smi', '-i', gpu,
                            '--query-compute-apps=pid,process_name,used_memory',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError('Cannot inspect the selected GPU: ' + str(error))
    if p.returncode:
        raise RuntimeError('nvidia-smi failed: ' + p.stderr.strip())
    if p.stdout.strip():
        raise RuntimeError('GPU has active compute processes; finish the current task before this serial queue:\n' + p.stdout.strip())


def report_status(api, args, plan, jobs):
    print('QUEUE: UIEB, seed=123, three independently trained removal variants.', flush=True)
    print('RECIPE: 1000 epochs; batch=4; lr=0.001; original prepared configs.', flush=True)
    for index, (job, (_, _, label)) in enumerate(zip(jobs, TARGETS), 1):
        done = api.experiment_for(args, job)
        record = args.work_root / 'job_records' / (job['id'] + '.json')
        status = 'REUSE COMPLETED' if done else ('INCOMPLETE RECORD' if record.is_file() else 'TRAIN REQUIRED')
        print(f'[{index}/3] {label}: {job["id"]} -- {status}', flush=True)
        if done:
            print('      experiment:', done, flush=True)
    print('Plan/config/package/model files are unchanged.', flush=True)


def verify_results(args):
    path = args.work_root / ('test_results_' + GROUP + '.csv')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = [job_id for job_id, _, _ in TARGETS]
    if [r['id'] for r in rows] != expected or any(int(r['seed']) != 123 for r in rows):
        raise RuntimeError('Result CSV does not contain exactly the requested three seed123 jobs')
    print('THREE SEED123 REMOVALS COMPLETE:', path, flush=True)
    print('RESULTS REVIEW:', args.work_root / 'revision_results_review.zip', flush=True)
    print('Each variant has one seed123 result here; this is not yet a three-seed ablation table.', flush=True)


def execute(api, args):
    plan, jobs = validate(api, args)
    report_status(api, args, plan, jobs)
    if args.action == 'check':
        print('CHECK PASS: target selection, frozen files, configs, dataset lists and previous CUDA preflight verified.', flush=True)
        print('This check is read-only and does not load a model or initialize CUDA.', flush=True)
        return
    if args.action == 'run':
        gpu_idle(args.device)
        # Original run() owns revision_v1/queue.lock, skip-completed behavior,
        # exact child-job dispatch and evaluate-after, using the filtered group.
        api.run(args)
    elif args.action == 'evaluate':
        if any(api.experiment_for(args, job) is None for job in jobs):
            raise RuntimeError('One or more requested jobs are incomplete; finish training before evaluation')
        gpu_idle(args.device)
        with (args.work_root / 'queue.lock').open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            api.evaluate(args)
    verify_results(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['check', 'run', 'evaluate'])
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--work-root', type=Path)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--restart-incomplete', action='store_true',
                        help='Start a new experiment for an incomplete record; does not resume optimizer state or delete the previous experiment')
    options = parser.parse_args()
    root = options.project_root.expanduser().resolve()
    args = SimpleNamespace(action=options.action, project_root=root,
                           work_root=(options.work_root or root / 'revision_v1').expanduser().resolve(),
                           device=options.device, group=GROUP, job=None,
                           restart_incomplete=options.restart_incomplete, evaluate_after=True)
    execute(load_api(root), args)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, StopIteration, KeyError) as error:
        print('STOP:', error, file=sys.stderr, flush=True)
        raise SystemExit(1)
