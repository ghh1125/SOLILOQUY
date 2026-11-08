from dataclasses import asdict


import json


import math


import time


from src.core.editor import LatentEditor, accept_edit


from src.core.latent import ResponseMemory, bind_control


from src.utils.io_utils import atomic_json, digest, validate_audit, OfflineAnswers


from src.core.sensing import ReceiverResponse


from src.utils.text import splice


class SharedStateEditor(LatentEditor):
    """Same editor, carrying its current expression vectors into each rewrite."""
    def _execute(self,question,text,parts,scores,memory,plan,body_beta,execution_latent,
                 *,latent_control=None):
        if not execution_latent or memory is None or latent_control is not None:
            raise ValueError('Shared-state arm needs current direct response and latent execution')
        records = [r for r in plan['latent'] if r['stage']=='expression']
        control = bind_control(question,text,plan['span'],plan['style'],memory,records)
        return super()._execute(question,text,parts,scores,memory,plan,body_beta,True,
                                latent_control=control)
