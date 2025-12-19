"""Assignment - making a sklearn estimator and cv splitter.

The goal of this assignment is to implement by yourself:

- a scikit-learn estimator for the KNearestNeighbors for classification
  tasks and check that it is working properly.
- a scikit-learn CV splitter where the splits are based on a Pandas
  DateTimeIndex.

Detailed instructions for question 1:
The nearest neighbor classifier predicts for a point X_i the target y_k of
the training sample X_k which is the closest to X_i. We measure proximity with
the Euclidean distance. The model will be evaluated with the accuracy (average
number of samples corectly classified). You need to implement the `fit`,
`predict` and `score` methods for this class. The code you write should pass
the test we implemented. You can run the tests by calling at the root of the
repo `pytest test_sklearn_questions.py`. Note that to be fully valid, a
scikit-learn estimator needs to check that the input given to `fit` and
`predict` are correct using the `validate_data, check_is_fitted` functions
imported in this file.
You can find more information on how they should be used in the following doc:
https://scikit-learn.org/stable/developers/develop.html#rolling-your-own-estimator.
Make sure to use them to pass `test_nearest_neighbor_check_estimator`.


Detailed instructions for question 2:
The data to split should contain the index or one column in
datatime format. Then the aim is to split the data between train and test
sets when for each pair of successive months, we learn on the first and
predict of the following. For example if you have data distributed from
november 2020 to march 2021, you have have 4 splits. The first split
will allow to learn on november data and predict on december data, the
second split to learn december and predict on january etc.

We also ask you to respect the pep8 convention: https://pep8.org. This will be
enforced with `flake8`. You can check that there is no flake8 errors by
calling `flake8` at the root of the repo.

Finally, you need to write docstrings for the methods you code and for the
class. The docstring will be checked using `pydocstyle` that you can also
call at the root of the repo.

Hints
-----
- You can use the function:

from sklearn.metrics.pairwise import pairwise_distances

to compute distances between 2 sets of samples.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.model_selection import BaseCrossValidator
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


class KNearestNeighbors(ClassifierMixin, BaseEstimator):
    """KNearestNeighbors classifier."""

    def __init__(self, n_neighbors=1):
        """Initialize the classifier.

        Parameters
        ----------
        n_neighbors : int, default=1
            Number of nearest neighbors used for voting.
        """
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        """Fit the nearest neighbors classifier."""
        X, y = validate_data(self, X, y)

        if type_of_target(y) == "continuous":
            raise ValueError("continuous target is not supported")

        self.classes_ = np.unique(y)
        self.X_ = X
        self.y_ = y
        return self

    def predict(self, X):
        """Predict class labels for samples in X."""
        check_is_fitted(self, attributes=["X_", "y_", "classes_"])
        X = validate_data(self, X, reset=False)

        distances = pairwise_distances(X, self.X_)
        neighbors_idx = np.argsort(distances, axis=1)[:, : self.n_neighbors]

        y_pred = np.empty(X.shape[0], dtype=self.y_.dtype)
        for i, idx in enumerate(neighbors_idx):
            labels = self.y_[idx]
            values, counts = np.unique(labels, return_counts=True)
            y_pred[i] = values[np.argmax(counts)]

        return y_pred

    def score(self, X, y):
        """Return accuracy on the given test data."""
        return np.mean(self.predict(X) == y)


class MonthlySplit(BaseCrossValidator):
    """Cross-validator based on monthly time splits."""

    def __init__(self, time_col="index"):
        """Initialize the cross-validator.

        Parameters
        ----------
        time_col : str, default="index"
            Column name containing datetime information.
            Use "index" to rely on the DataFrame index.
        """
        self.time_col = time_col

    def __repr__(self):
        """Return string representation."""
        return f"MonthlySplit(time_col='{self.time_col}')"

    def _get_datetime(self, X):
        """Extract datetime index from X."""
        if isinstance(X, pd.Series):
            time = X.index
        elif isinstance(X, pd.DataFrame):
            if self.time_col == "index":
                time = X.index
            else:
                if self.time_col not in X.columns:
                    raise ValueError("datetime")
                time = X[self.time_col]
        else:
            raise ValueError("datetime")

        if isinstance(time, pd.Series):
            if not pd.api.types.is_datetime64_any_dtype(time):
                raise ValueError("datetime")
            time = pd.DatetimeIndex(time)

        if not isinstance(time, pd.DatetimeIndex):
            raise ValueError("datetime")

        return time

    def get_n_splits(self, X, y=None, groups=None):
        """Return number of splitting iterations."""
        time = self._get_datetime(X)
        return max(len(time.to_period("M").unique()) - 1, 0)

    def split(self, X, y=None, groups=None):
        """Generate train/test indices.

        If time_col == "index":
            expanding (cumulative) training window.
        Else:
            rolling one-month training window.
        """
        time = self._get_datetime(X)

        order = np.argsort(time.values)
        time_sorted = time.values[order]

        months = pd.PeriodIndex(time_sorted, freq="M")
        unique_months = np.sort(months.unique())

        if self.time_col == "index":
            # cumulative / expanding window
            for test_month in unique_months[1:]:
                train_idx = order[months < test_month]
                test_idx = order[months == test_month]
                yield train_idx, test_idx
        else:
            for prev_month, curr_month in zip(
                unique_months[:-1], unique_months[1:]
            ):
                train_idx = order[months == prev_month]
                test_idx = order[months == curr_month]
                yield train_idx, test_idx
