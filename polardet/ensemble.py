import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import f1_score, log_loss


def sigmoid(logits):
    return 1.0 / (1.0 + np.exp(-logits))


class MultiLabelEnsembler:
    def __init__(self):
        self.temps = None
        self.weights = None
        self.thresholds = None

    def _get_probs(self, outputs, is_logprob, temps=None):
        """Converts raw outputs to probabilities [0, 1]."""
        if is_logprob:
            return np.exp(np.clip(outputs, -20, 0))
        else:
            t = temps if temps is not None else 1.0
            return sigmoid(outputs / t)

    def fit(self, outputs, y_true, is_logprob):
        """
        outputs: List of N arrays (N, L)
        y_true: Ground truth binary matrix (N, L)
        is_logprob_flags: List of N booleans (N)
        """
        n_labels = y_true.shape[-1]
        n_models = len(outputs)

        # learn temperatures
        self.temps = np.ones((n_models, n_labels))
        for model in range(n_models):
            if not is_logprob[model]:
                for label in range(n_labels):
                    res = minimize(
                        self._temp_obj,
                        [1.5],
                        args=(outputs[model][:, label], y_true[:, label]),
                        bounds=[(0.01, 10.0)],
                    )
                    self.temps[model, label] = res.x[0]

        # convert to probas
        all_probs = [
            self._get_probs(outputs[m], is_logprob[m], self.temps[m])
            for m in range(n_models)
        ]

        # learn weights per label and model
        self.weights = np.zeros((n_labels, n_models))
        for label in range(n_labels):
            label_probs = [p[:, label] for p in all_probs]
            res = minimize(
                self._weight_obj,
                [1 / n_models] * n_models,
                args=(label_probs, y_true[:, label]),
                bounds=[(0, 1)] * n_models,
            )
            self.weights[label] = res.x / np.sum(res.x)

        # learn thresholds
        ensemble_p = self._blend(all_probs)
        self.thresholds = np.zeros(n_labels)
        t_grid = np.linspace(0.01, 0.95, 50)

        for label in range(n_labels):
            best_f1, best_t = -1, 0.5
            for t in t_grid:
                score = f1_score(
                    y_true[:, label],
                    (ensemble_p[:, label] >= t).astype(int),
                    average="macro",
                )
                if score > best_f1:
                    best_f1, best_t = score, t
            self.thresholds[label] = best_t

    def _blend(self, probs_list):
        """Applies learned weights to probability arrays."""
        n_samples, n_labels = probs_list[0].shape
        out = np.zeros((n_samples, n_labels))
        for label in range(n_labels):
            for m in range(len(probs_list)):
                out[:, label] += self.weights[label, m] * probs_list[m][:, label]
        return out

    def _temp_obj(self, t, logits, y):
        p = sigmoid(logits / t)
        return log_loss(y, p, labels=[0, 1])

    def _weight_obj(self, w, p_list, y):
        w_norm = w / np.sum(w)
        p_ens = sum(wi * pi for wi, pi in zip(w_norm, p_list))
        return log_loss(y, p_ens, labels=[0, 1])

    def predict(self, test_outputs, is_logprob_flags):
        """Transforms raw test data into final binary predictions."""
        all_probs = [
            self._get_probs(test_outputs[m], is_logprob_flags[m], self.temps[m])
            for m in range(len(test_outputs))
        ]
        ensemble_p = self._blend(all_probs)
        return (ensemble_p >= self.thresholds).astype(int)
