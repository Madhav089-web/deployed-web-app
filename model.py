import numpy as np
from scipy.stats import invgamma, norm, t
from typing import Dict, Any, Tuple

class BayesianAR1:
    def __init__(self, mu_0: float = 0.0, V_0: float = 1.0, a_0: float = 0.01, b_0: float = 0.01):
        self.mu_0 = mu_0
        self.V_0 = V_0
        self.a_0 = a_0
        self.b_0 = b_0
        
        self.mu_n = mu_0
        self.V_n = V_0
        self.a_n = a_0
        self.b_n = b_0

    def fit(self, X: np.ndarray, y: np.ndarray):
        n = len(y)
        XX = np.sum(X**2)
        Xy = np.sum(X * y)
        yy = np.sum(y**2)
        
        inv_V_n = (1.0 / self.V_0) + XX
        self.V_n = 1.0 / inv_V_n
        
        self.mu_n = self.V_n * ((1.0 / self.V_0) * self.mu_0 + Xy)
        
        self.a_n = self.a_0 + n / 2.0
        
        self.b_n = self.b_0 + 0.5 * (yy + (self.mu_0**2 / self.V_0) - (self.mu_n**2 / self.V_n))

    def get_summary(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        n = len(y)
        phi_mean = self.mu_n
        sigma_sq_mean = self.b_n / (self.a_n - 1) if self.a_n > 1 else self.b_n / self.a_n
        
        y_pred = phi_mean * X
        residuals = y - y_pred
        rss = np.sum(residuals**2)
        
        log_lik = -0.5 * n * np.log(2 * np.pi * sigma_sq_mean) - (rss / (2 * sigma_sq_mean))
        
        k = 2 
        aic = 2 * k - 2 * log_lik
        bic = k * np.log(n) - 2 * log_lik
        
        scale_phi = np.sqrt((self.b_n / self.a_n) * self.V_n)
        ci_phi = t.interval(0.95, df=2 * self.a_n, loc=self.mu_n, scale=scale_phi)
        
        return {
            'phi_posterior_mean': float(phi_mean),
            'phi_posterior_var': float(sigma_sq_mean * self.V_n),
            'phi_ci_lower': float(ci_phi[0]),
            'phi_ci_upper': float(ci_phi[1]),
            'sigma_sq_posterior_mean': float(sigma_sq_mean),
            'aic': float(aic),
            'bic': float(bic),
            'log_lik': float(log_lik),
            'rss': float(rss),
            'residual_mean': float(np.mean(residuals)),
            'residual_std': float(np.std(residuals)),
            'residuals': residuals.tolist()
        }

    def sample_posterior(self, n_samples: int = 5000) -> Tuple[np.ndarray, np.ndarray]:
        sigma_sq_samples = invgamma.rvs(self.a_n, scale=self.b_n, size=n_samples)
        phi_samples = norm.rvs(loc=self.mu_n, scale=np.sqrt(sigma_sq_samples * self.V_n))
        
        return phi_samples, sigma_sq_samples

    def forecast(self, last_value: float, steps: int = 10) -> np.ndarray:
        forecasts = np.zeros(steps)
        current_y = last_value
        
        for i in range(steps):
            current_y = self.mu_n * current_y
            forecasts[i] = current_y
            
        return forecasts
