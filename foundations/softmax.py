import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        adjusted = z - np.max(z)
        exps = np.exp(adjusted)
        res = exps / np.sum(exps)
        return np.round(res, 4)
        pass
