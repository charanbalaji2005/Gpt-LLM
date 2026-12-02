"""Compatibility shim: diagnostics were merged into krishna.evaluation.diagnostics (2026-12-02)."""
from krishna.evaluation.diagnostics import *  # noqa: F401,F403
from krishna.evaluation.diagnostics import (audit_chat_data, audit_model, audit_pretrain_bin,  # noqa: F401
                                            behaviour, compare_checkpoints, find_artifacts, lstm_influence,
                                            run, sft_val_loss)
