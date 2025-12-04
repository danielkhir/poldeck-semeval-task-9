import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import WeightedRandomSampler
from transformers import Trainer


class PolarizationTrainer(Trainer):
    def _get_train_sampler(self, train_dataset):
        labels = np.array(train_dataset.labels)
        class_weights = compute_class_weight(
            "balanced", classes=np.array([0, 1]), y=labels
        )
        sample_weights = np.where(labels == 0, class_weights[0], class_weights[1])
        return WeightedRandomSampler(
            sample_weights, num_samples=len(labels), replacement=True
        )
