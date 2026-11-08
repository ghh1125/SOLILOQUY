"""Answer-free choice-distribution sensing for multiple-choice reading.

Only the four task-supplied labels are scored internally. No label is selected,
decoded, appended to the context, or obtained from gold. The frozen reference
and context-free comparison remain fixed through the same eight-round editor.
"""
import torch
import torch.nn.functional as F
from src.core.sensing import ReceiverResponse, Probe


class ChoiceResponse(ReceiverResponse):
    def __init__(self, runner, config, *, answer_format="qa", segmenter=None):
        super().__init__(runner, config, answer_format=answer_format, segmenter=segmenter)
        groups = [runner.ids(label) for label in "ABCD"]
        if any(len(ids) != 1 for ids in groups) or len({ids[0] for ids in groups}) != 4:
            raise ValueError("Choice sensing requires four distinct native single-token labels")
        self.choice_ids = tuple(ids[0] for ids in groups)

    def _log_probs(self, features):
        head = self.runner.model.get_output_embeddings()
        indices = torch.tensor(self.choice_ids, device=head.weight.device)
        weight = head.weight.index_select(0, indices)
        bias = getattr(head, "bias", None)
        if bias is not None:
            bias = bias.index_select(0, indices)
        value = F.linear(features.to(device=weight.device, dtype=weight.dtype), weight, bias)
        return value.float().log_softmax(-1)

    @torch.no_grad()
    def make_probe(self, question, text):
        # Same source/question template and frozen final hidden state as before.
        # No soft answer continuation: EOS/style mass is outside the task objective.
        layers = list(self.runner.gated_layers)
        reference = self._features(question, [text], layers)[0]
        null = self._features(question, [""], layers)[0]
        norms = (reference - null).norm(dim=-1).cpu().tolist()
        return Probe(reference.cpu().tolist(), null.cpu().tolist(), layers, norms, 1.,
                     kind="native_choice_distribution_v1", continuation=[], completion_mass=[])

    def measure(self, question, text, probe):
        result = super().measure(question, text, probe)
        result.details.update(response_vocabulary="task_labels_ABCD",
                              response_positions="first_native_answer_position_only",
                              choice_token_ids=list(self.choice_ids),
                              gradient_objective="fixed_choice_context_null_contrast")
        return result
