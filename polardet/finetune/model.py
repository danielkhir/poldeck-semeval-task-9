from torch import nn
from transformers.models.deberta_v2.modeling_deberta_v2 import (
    ContextPooler,
    DebertaV2ForSequenceClassification,
    DebertaV2Model,
)


class PolarizationDeberta(DebertaV2ForSequenceClassification):
    def __init__(self, config):
        super(DebertaV2ForSequenceClassification, self).__init__(config)

        num_labels = getattr(config, "num_labels", 2)
        self.num_labels = num_labels

        self.deberta = DebertaV2Model(config)
        self.pooler = ContextPooler(config)
        output_dim = self.pooler.output_dim

        self.classifier = nn.Linear(output_dim, num_labels)
        self.classifier = nn.Sequential(
            nn.Linear(output_dim, 128),
            nn.Linear(128, 2),
        )

        drop_out = getattr(config, "cls_dropout", None)
        drop_out = self.config.hidden_dropout_prob if drop_out is None else drop_out
        self.dropout = nn.Dropout(drop_out)

        # Initialize weights and apply final processing
        self.post_init()
