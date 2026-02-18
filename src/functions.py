
import numpy as np

def rastrigin(x):
    x = np.atleast_2d(x)
    A = 10.0
    return A * x.shape[1] + np.sum(x**2 - A * np.cos(2*np.pi*x), axis=1)

def rosenbrock(x):
    x = np.atleast_2d(x)
    a, b = 1.0, 100.0
    return (a - x[:, 0])**2 + b * (x[:, 1] - x[:, 0]**2)**2

def ackley(x):
    x = np.atleast_2d(x)
    a, b, c = 20.0, 0.2, 2*np.pi
    x1, x2 = x[:, 0], x[:, 1]
    term1 = -a * np.exp(-b * np.sqrt(0.5*(x1**2 + x2**2)))
    term2 = -np.exp(0.5*(np.cos(c*x1) + np.cos(c*x2)))
    return term1 + term2 + a + np.e
