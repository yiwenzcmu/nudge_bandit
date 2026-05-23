"""Bandit algorithm zoo. All implementations expose the Bandit interface from `base`."""

from .base import Bandit
from .epsilon_greedy import EpsilonGreedy
from .linucb import LinUCB
from .neural import NeuralBandit
from .thompson import ThompsonSampling

__all__ = ["Bandit", "EpsilonGreedy", "ThompsonSampling", "LinUCB", "NeuralBandit"]
