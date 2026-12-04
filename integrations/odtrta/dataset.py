"""The odtrta dataset as a Praxis sampler: documents from the session's
stream, each keyed so its per-token results come back to it."""

from praxis.data.datasets.base import PraxisSampler
from praxis.tasks import TaskType

# Mixture weight, the one ``synthetic-tool-calling`` carries (TOOLS_WEIGHT):
# odtrta is its replacement. Documents are short, so the share of tokens is
# far below the share of documents.
WEIGHT = 1.0


class OdtrtaDataset(PraxisSampler):
    def __init__(self, session):
        super().__init__(session.tokenizer)
        self.session = session
        self.dataset_path = "odtrta"
        self.weight = WEIGHT
        # Each document tags its own task (documents.TASK_BY_BASE); this is
        # only the fallback the manager would use for an untagged one.
        self.task_type = int(TaskType.CONVERSATION)

    def get_document(self):
        return self.session.next_document()

    def fill_sequence_cache(self):
        raise NotImplementedError("odtrta documents come from get_document()")

    def state_dict(self):
        return self.session.state_dict()

    def load_state_dict(self, state):
        self.session.load_state_dict(state)
