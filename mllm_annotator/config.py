"""YAML config loading. Relative paths resolve against the repository root."""
import os

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def path(p):
    p = os.fspath(p)
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(ROOT, p))


def load(config_path, overrides=()):
    """overrides: "a.b.c=value" strings, the value parsed as YAML."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node[k]
        node[leaf] = yaml.safe_load(value)
    return cfg
