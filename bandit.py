import numpy as np
import random
class LinUCB:
    def __init__(self, z_t_as : np.ndarray, alpha : float) -> None:
        # shape of (arm_number, k)
        self.z_t_as = z_t_as
        self.alpha = alpha
        self.reset()
    def reset(self):
        _, k = self.z_t_as.shape
        self.A_0 = np.identity(k)
        self.b_0 = np.zeros(k)
        self.history = []
    def choose_arm(self):
        if len(self.history) < 10:
            arm = random.randrange(len(self.z_t_as))
        else:
            # ridge regression
            inv_A0 = np.linalg.inv(self.A_0)
            beta_hat = inv_A0 @ self.b_0
            s_t_a = np.einsum('ij,jk,ik->i', self.z_t_as, inv_A0, self.z_t_as)
            p_t_a = self.z_t_as @ beta_hat + self.alpha * s_t_a
            p_t_a[np.array(self.history,dtype=np.int32)] = -np.inf
            arm = p_t_a.argmax()
        self.history.append(arm)
        return int(arm)
    def get_theta(self):
        inv_A0 = np.linalg.inv(self.A_0)
        beta_hat = inv_A0 @ self.b_0
        return beta_hat
    def update(self, arm : int, reward:float):
        z_t_a = self.z_t_as[arm]
        self.A_0 += np.outer(z_t_a, z_t_a)
        self.b_0 += reward * z_t_a

    def save(self, path : str):
        import pickle
        # Dump the instance to a file
        with open(path, "wb") as f:
            pickle.dump(self, f)
