from sklearn.base import BaseEstimator, ClassifierMixin
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes, TwoLocal, PauliFeatureMap
from qiskit_algorithms.optimizers import COBYLA, SPSA, ADAM
from tqdm import tqdm


class VQCWrapper(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        n_qubits: int,
        feature_map: str = "ZZ",
        feature_reps: int = 2,
        ansatz: str = "RealAmplitudes",
        ansatz_reps: int = 3,
        ansatz_entanglement: str = "full",
        feature_entanglement: str = "full",
        alpha: float = 0.1,
        optimizer: str = "COBYLA",
        maxiter: int = 150,
        learning_rate: float = None,
        loss: str = "cross_entropy",
        bar_desc: str = "Training",
        position: int = 0
    ):
        self.n_qubits       = n_qubits
        self.feature_map    = feature_map
        self.feature_reps   = feature_reps
        self.ansatz         = ansatz
        self.ansatz_reps    = ansatz_reps
        self.ansatz_entanglement   = ansatz_entanglement
        self.feature_entanglement   = feature_entanglement
        self.optimizer      = optimizer
        self.maxiter        = maxiter
        self.learning_rate  = learning_rate
        self.loss           = loss
        self.pbar           = None
        self.alpha          = alpha
        self.loss_vals      = []
        self.bar_desc       = bar_desc
        self.position       = position
        # will be set in .fit()
        self._vqc = None

    def set_pbar(self, bar_desc, position):
        # create a tqdm bar
        self.pbar = tqdm(
            total=self.maxiter,
            desc=bar_desc,
            position=position,
            leave=True,
            dynamic_ncols=True
        )

    def callback(self, weights, loss_value):
        self.loss_vals.append(loss_value)
        
        # Create progress bar if it doesn't exist yet (needed for GridSearchCV)
        if self.pbar is None:
            # Create a default progress bar
            self.pbar = tqdm(
                total=self.maxiter,
                desc=self.bar_desc,
                position=self.position,
                leave=True,
                dynamic_ncols=True
            )
        
        self.pbar.update(1)
        # Calculate current iteration and percentage
        current_iter = len(self.loss_vals)
        percentage = (current_iter / self.maxiter) * 100 if self.maxiter > 0 else 0
        self.pbar.set_postfix({
            'iter': f"{current_iter}/{self.maxiter}",
            'progress': f"{percentage:.1f}%",
            'loss': f"{loss_value:.4f}"})


    def build_feature_map(self):
        if self.feature_map == "ZZ":
            return ZZFeatureMap(feature_dimension=self.n_qubits, reps=self.feature_reps, entanglement=self.feature_entanglement)
        elif self.feature_map == "Pauli":
            return PauliFeatureMap(feature_dimension=self.n_qubits, reps=self.feature_reps, entanglement=self.feature_entanglement, alpha=self.alpha)
        else:
            raise ValueError(f"Unknown feature map: {self.feature_map}")

    def build_ansatz(self):
        if self.ansatz == "RealAmplitudes":
            return RealAmplitudes(num_qubits=self.n_qubits,reps=self.ansatz_reps,entanglement=self.ansatz_entanglement)
        elif self.ansatz == "TwoLocal":
            return TwoLocal(num_qubits=self.n_qubits, reps=self.ansatz_reps, entanglement=self.ansatz_entanglement)
        else:
            raise ValueError(f"Unknown ansatz: {self.ansatz}")

    def build_optimizer(self):
        if self.optimizer == "COBYLA":
            return COBYLA(maxiter=self.maxiter)
        # elif self.optimizer == "ADAM":
        #     return ADAM(maxiter=self.maxiter)
        elif self.optimizer == "SPSA":
            return SPSA(maxiter=self.maxiter, learning_rate=self.learning_rate)
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer}")

    def fit(self, X, y):
        fm = self.build_feature_map()
        ans = self.build_ansatz()
        opt = self.build_optimizer()
        self._vqc = VQC(
            feature_map=fm,
            ansatz=ans,
            optimizer=opt,
            loss=self.loss,
            callback=self.callback
        )
        self._vqc.fit(X, y)
        self.pbar.close()
        return self

    def predict(self, X):
        return self._vqc.predict(X)

    def score(self, X, y):
        return self._vqc.score(X, y)
