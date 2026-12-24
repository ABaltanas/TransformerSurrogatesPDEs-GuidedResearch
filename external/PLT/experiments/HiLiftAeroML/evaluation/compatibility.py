"""Validate checkpoint configurations and dataset splits before evaluation."""
from experiments.common.config import config_fingerprint


def check_checkpoint(saved, config, splits, current=None):
    if saved['config'] != config or saved.get('config_sha256') != config_fingerprint(config):
        raise ValueError("Checkpoint config mismatch. Use this workspace's config.resolved.yaml.")
    if saved['splits'] != splits:
        raise ValueError('Checkpoint split mismatch. Never substitute a checkpoint from another split.')
    return {'mode': 'experiment_contract',
            'reason': 'Checkpoint configuration and dataset splits match. Source identity is not checked.'}
